//! Tiny thread-parking executor used by tests and synchronous call sites.

use std::future::Future;
use std::sync::Arc;
use std::task::{Context, Poll, Wake};
use std::thread::{self, Thread};
struct ThreadWaker(Thread);

impl Wake for ThreadWaker {
    fn wake(self: Arc<Self>) {
        self.0.unpark();
    }
}

/// Drive `fut` to completion on the current thread.
pub fn block_on<F: Future>(fut: F) -> F::Output {
    let mut fut = Box::pin(fut);
    let waker = std::task::Waker::from(Arc::new(ThreadWaker(thread::current())));
    let mut cx = Context::from_waker(&waker);
    loop {
        match fut.as_mut().poll(&mut cx) {
            Poll::Ready(value) => return value,
            Poll::Pending => thread::park(),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::pin::Pin;

    #[test]
    fn returns_immediate_value() {
        assert_eq!(block_on(async { 1 + 1 }), 2);
    }

    #[test]
    fn wakes_itself_once_then_completes() {
        // A future that wakes its own waker exactly once before resolving:
        // verifies park()/unpark() round-trips without spinning forever.
        struct WakeOnce {
            woken: bool,
        }
        impl Future for WakeOnce {
            type Output = u8;
            fn poll(mut self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<u8> {
                if self.woken {
                    Poll::Ready(7)
                } else {
                    self.woken = true;
                    cx.waker().wake_by_ref();
                    Poll::Pending
                }
            }
        }
        assert_eq!(block_on(WakeOnce { woken: false }), 7);
    }

    #[test]
    fn nested_block_on_value_propagates() {
        let outer = block_on(async { block_on(async { "nested" }) });
        assert_eq!(outer, "nested");
    }
}
