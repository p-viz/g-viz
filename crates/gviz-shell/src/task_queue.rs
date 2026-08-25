//! Single background worker executing queued tasks with future results
//! (adapted from rWSIUI/VSIUI task queue).
//!
//! The worker thread runs with an enlarged stack: shader compilation
//! (MilkDrop math / transpiler recursion in later phases) overflows the
//! default 2 MB stack.

use crate::oneshot;
use std::panic::{AssertUnwindSafe, UnwindSafe};
use std::sync::mpsc;
use std::thread::{self, JoinHandle};

/// Worker thread stack size. Matches t-viz's visualizer-thread sizing
/// (`4 MB`); do not reduce without testing a full MilkDrop preset compile.
const WORKER_STACK_SIZE: usize = 4 * 1024 * 1024;

/// Error returned when submitting to a shut-down queue.
#[derive(Debug, Clone, Copy, PartialEq, Eq, thiserror::Error)]
pub enum TaskQueueError {
    /// The queue has been shut down.
    #[error("task queue is closed")]
    Closed,
}

type Job = Box<dyn FnOnce() + Send + 'static>;

/// Single-worker task queue. `spawn` returns a future resolving to the
/// task's result; tasks run FIFO and never concurrently.
///
/// Shutdown semantics mirror the C++ original: pending tasks are drained
/// before the worker joins, and a panicking task neither kills the worker
/// nor affects subsequent tasks.
pub struct TaskQueue {
    sender: Option<mpsc::Sender<Job>>,
    handle: Option<JoinHandle<()>>,
}

impl Default for TaskQueue {
    fn default() -> Self {
        Self::new()
    }
}

impl TaskQueue {
    /// Create the queue and start its worker thread.
    pub fn new() -> Self {
        let (sender, receiver) = mpsc::channel::<Job>();
        let handle = thread::Builder::new()
            .name("gviz-task-worker".to_owned())
            .stack_size(WORKER_STACK_SIZE)
            .spawn(move || worker_loop(receiver))
            .expect("TaskQueue: failed to spawn worker thread");
        crate::logger::info("TaskQueue: Initializing background worker thread");
        Self {
            sender: Some(sender),
            handle: Some(handle),
        }
    }

    /// Submit `task`; returns a future that resolves to its result.
    ///
    /// A panicking task resolves as [`oneshot::RecvError`] and is logged.
    pub fn spawn<F, T>(&self, task: F) -> Result<oneshot::Receiver<T>, TaskQueueError>
    where
        F: FnOnce() -> T + UnwindSafe + Send + 'static,
        T: Send + 'static,
    {
        let (tx, rx) = oneshot::channel();
        let job: Job = Box::new(move || {
            match std::panic::catch_unwind(AssertUnwindSafe(task)) {
                Ok(value) => {
                    let _ = tx.send(value);
                }
                Err(payload) => {
                    crate::logger::error(format!(
                        "TaskQueue: Uncaught panic in worker task: {}",
                        payload_message(&payload)
                    ));
                    // Dropping the sender cancels the receiver.
                }
            }
        });

        self.sender
            .as_ref()
            .ok_or(TaskQueueError::Closed)?
            .send(job)
            .map_err(|_| TaskQueueError::Closed)?;

        Ok(rx)
    }

    /// Disconnect the queue and join the worker after draining all pending
    /// tasks. Idempotent; subsequent calls are no-ops.
    pub fn shutdown(&mut self) {
        let Some(sender) = self.sender.take() else {
            return;
        };
        crate::logger::info("TaskQueue: Shutting down worker thread");
        drop(sender);
        if let Some(handle) = self.handle.take() {
            let _ = handle.join();
        }
    }
}

impl Drop for TaskQueue {
    fn drop(&mut self) {
        self.shutdown();
    }
}

fn worker_loop(receiver: mpsc::Receiver<Job>) {
    crate::logger::debug("TaskQueue: Worker thread started successfully");

    // Iteration ends only once every sender is gone AND the channel is
    // empty — exactly the "drain pending tasks, then exit" contract.
    for job in receiver {
        job();
    }

    crate::logger::debug("TaskQueue: Worker thread terminating gracefully");
}

fn payload_message(payload: &Box<dyn std::any::Any + Send>) -> String {
    if let Some(s) = payload.downcast_ref::<&str>() {
        (*s).to_owned()
    } else if let Some(s) = payload.downcast_ref::<String>() {
        s.clone()
    } else {
        "<non-string panic payload>".to_owned()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::block_on;
    use std::sync::{Arc, Mutex};
    use std::thread;
    use std::time::Duration;

    #[test]
    fn future_resolves_with_task_result() {
        let queue = TaskQueue::new();
        let rx = queue.spawn(|| 40 + 2).expect("spawn ok");
        assert_eq!(block_on(rx), Ok(42));
    }

    #[test]
    fn tasks_execute_in_fifo_order_on_one_worker() {
        let queue = TaskQueue::new();
        let order = Arc::new(Mutex::new(Vec::<u32>::new()));

        let handles: Vec<_> = (0..8)
            .map(|i| {
                let order = Arc::clone(&order);
                queue
                    .spawn(move || {
                        thread::sleep(Duration::from_millis(i as u64 % 3));
                        order.lock().unwrap().push(i);
                        i
                    })
                    .expect("spawn ok")
            })
            .collect();

        for rx in handles {
            let _ = block_on(rx);
        }
        let got = order.lock().unwrap().clone();
        let mut expected = got.clone();
        expected.sort_unstable();
        assert_eq!(got, expected, "FIFO order required");
    }

    #[test]
    fn worker_never_runs_tasks_concurrently() {
        let queue = TaskQueue::new();
        let active = Arc::new(Mutex::new(0u32));
        let max_active = Arc::new(Mutex::new(0u32));

        let rxs: Vec<_> = (0..4)
            .map(|_| {
                let active = Arc::clone(&active);
                let max_active = Arc::clone(&max_active);
                queue
                    .spawn(move || {
                        let mut n = active.lock().unwrap();
                        *n += 1;
                        {
                            let mut max = max_active.lock().unwrap();
                            if *n > *max {
                                *max = *n;
                            }
                        }
                        thread::sleep(Duration::from_millis(10));
                        *n -= 1;
                    })
                    .expect("spawn ok")
            })
            .collect();

        for rx in rxs {
            let _ = block_on(rx);
        }
        assert_eq!(
            *max_active.lock().unwrap(),
            1,
            "single-worker serialization"
        );
    }

    #[test]
    fn panicking_task_does_not_kill_the_queue() {
        let queue = TaskQueue::new();

        let poisoned = queue
            .spawn(|| panic!("intentional test panic"))
            .expect("spawn ok");
        assert_eq!(block_on(poisoned), Err(crate::oneshot::RecvError));

        let survivor = queue.spawn(|| "still alive").expect("spawn ok");
        assert_eq!(block_on(survivor), Ok("still alive"));
    }

    #[test]
    fn shutdown_drains_pending_tasks_before_joining() {
        let mut queue = TaskQueue::new();
        let counter = Arc::new(Mutex::new(0usize));

        for _ in 0..16 {
            let counter = Arc::clone(&counter);
            queue
                .spawn(move || {
                    thread::sleep(Duration::from_millis(5));
                    *counter.lock().unwrap() += 1;
                })
                .expect("spawn ok");
        }

        queue.shutdown();
        assert_eq!(*counter.lock().unwrap(), 16, "all queued tasks drained");

        // Spawning after shutdown reports closure instead of hanging.
        assert!(matches!(queue.spawn(|| ()), Err(TaskQueueError::Closed)));
    }

    #[test]
    fn dropping_queue_waits_for_in_flight_task() {
        let finished = Arc::new(Mutex::new(false));
        let finished2 = Arc::clone(&finished);

        {
            let queue = TaskQueue::new();
            queue
                .spawn(move || {
                    thread::sleep(Duration::from_millis(100));
                    *finished2.lock().unwrap() = true;
                })
                .expect("spawn ok");
            // Scope ends mid-flight; Drop must join the running task.
        }

        assert!(*finished.lock().unwrap(), "drop joined the running task");
    }
}
