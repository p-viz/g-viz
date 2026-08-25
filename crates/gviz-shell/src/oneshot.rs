//! Minimal std-only oneshot channel whose receiver is a `Future`.

use std::future::Future;
use std::pin::Pin;
use std::sync::{Arc, Mutex};
use std::task::{Context, Poll, Waker};

/// Error produced when a sender is dropped without sending.
#[derive(Debug, Clone, Copy, PartialEq, Eq, thiserror::Error)]
#[error("oneshot canceled: sender dropped without sending")]
pub struct RecvError;

/// Error returned when the receiving end is gone before the value was delivered.
#[derive(Debug, PartialEq, Eq, thiserror::Error)]
#[error("oneshot send failed: receiver dropped")]
pub struct SendError<T>(pub T);

struct Inner<T> {
    value: Option<T>,
    sender_alive: bool,
    receiver_gone: bool,
    waker: Option<Waker>,
}

struct Shared<T> {
    inner: Mutex<Inner<T>>,
}

/// The sending half of an oneshot channel.
pub struct Sender<T> {
    shared: Arc<Shared<T>>,
}

/// The receiving half; awaits exactly one value.
pub struct Receiver<T> {
    shared: Arc<Shared<T>>,
}

impl<T> Sender<T> {
    /// Deliver `value`, waking any waiting receiver.
    pub fn send(self, value: T) -> Result<(), SendError<T>> {
        let mut inner = self.shared.inner.lock().expect("oneshot mutex poisoned");
        if inner.receiver_gone {
            return Err(SendError(value));
        }
        inner.value = Some(value);
        if let Some(waker) = inner.waker.take() {
            waker.wake();
        }
        Ok(())
    }
}

impl<T> Drop for Sender<T> {
    fn drop(&mut self) {
        let mut inner = self.shared.inner.lock().expect("oneshot mutex poisoned");
        inner.sender_alive = false;
        if let Some(waker) = inner.waker.take() {
            waker.wake();
        }
    }
}

impl<T> Receiver<T> {
    /// Non-blocking poll for an already-delivered value.
    pub fn try_recv(&mut self) -> Result<Option<T>, RecvError> {
        let mut inner = self.shared.inner.lock().expect("oneshot mutex poisoned");
        Self::take_inner(&mut inner)
    }

    fn take_inner(inner: &mut Inner<T>) -> Result<Option<T>, RecvError> {
        if let Some(value) = inner.value.take() {
            return Ok(Some(value));
        }
        if !inner.sender_alive {
            return Err(RecvError);
        }
        Ok(None)
    }
}

impl<T> Future for Receiver<T> {
    type Output = Result<T, RecvError>;

    fn poll(self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<Self::Output> {
        let mut inner = self.shared.inner.lock().expect("oneshot mutex poisoned");
        match Self::take_inner(&mut inner)? {
            Some(value) => Poll::Ready(Ok(value)),
            None => {
                inner.receiver_gone_marker(cx.waker().clone());
                Poll::Pending
            }
        }
    }
}

impl<T> Inner<T> {
    fn receiver_gone_marker(&mut self, waker: Waker) {
        // Named helper keeps poll() readable; stores/refreshes the waker.
        self.waker = Some(waker);
    }
}

impl<T> Drop for Receiver<T> {
    fn drop(&mut self) {
        let mut inner = self.shared.inner.lock().expect("oneshot mutex poisoned");
        inner.receiver_gone = true;
        inner.waker = None;
    }
}

/// Create a one-value channel. The receiver resolves to `Err(RecvError)`
/// if the sender is dropped before sending.
pub fn channel<T>() -> (Sender<T>, Receiver<T>) {
    let shared = Arc::new(Shared {
        inner: Mutex::new(Inner {
            value: None,
            sender_alive: true,
            receiver_gone: false,
            waker: None,
        }),
    });
    (
        Sender {
            shared: Arc::clone(&shared),
        },
        Receiver { shared },
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::block_on;
    use std::thread;
    use std::time::Duration;

    #[test]
    fn resolves_with_sent_value() {
        let (tx, rx) = channel::<u32>();
        tx.send(42).expect("send should succeed");
        assert_eq!(block_on(rx), Ok(42));
    }

    #[test]
    fn resolves_when_sender_is_on_another_thread() {
        let (tx, rx) = channel::<String>();
        thread::spawn(move || {
            thread::sleep(Duration::from_millis(20));
            let _ = tx.send("hello".to_owned());
        });
        assert_eq!(block_on(rx), Ok("hello".to_owned()));
    }

    #[test]
    fn sender_drop_without_send_cancels_receiver() {
        let (tx, rx) = channel::<u32>();
        drop(tx);
        assert!(matches!(block_on(rx), Err(RecvError)));
    }

    #[test]
    fn send_after_receiver_dropped_fails() {
        let (tx, rx) = channel::<u32>();
        drop(rx);
        assert_eq!(tx.send(7), Err(SendError(7)));
    }

    #[test]
    fn try_recv_reports_pending_then_value() {
        let (tx, mut rx) = channel::<u32>();
        assert_eq!(rx.try_recv(), Ok(None));
        tx.send(5).unwrap();
        assert_eq!(rx.try_recv(), Ok(Some(5)));
        // Drained: further attempts report cancellation (sender gone).
        assert!(matches!(rx.try_recv(), Err(RecvError)));
    }

    #[test]
    fn value_observed_by_waking_thread() {
        let (tx, rx) = channel::<u64>();
        let handle = thread::spawn(move || block_on(rx));
        tx.send(u64::MAX).unwrap();
        assert_eq!(handle.join().unwrap(), Ok(u64::MAX));
    }
}
