use deepseek_ultrafast_model::limits::{MAX_M, OUT_CAP};
use deepseek_ultrafast_kv_transfer::TokenMatch;
use std::sync::{Arc, Mutex, atomic::AtomicBool, mpsc::Sender};
use tokio::sync::mpsc::UnboundedSender;

/// Shared admission handle. Closing it disconnects the queue even if a caller retains a clone.
#[derive(Clone)]
pub struct JobSender(Arc<Mutex<Option<Sender<Job>>>>);

impl JobSender {
    pub(crate) fn new(sender: Sender<Job>) -> Self {
        Self(Arc::new(Mutex::new(Some(sender))))
    }

    pub fn send(&self, job: Job) -> Result<(), std::sync::mpsc::SendError<Job>> {
        match self.0.lock().unwrap().as_ref() {
            Some(sender) => sender.send(job),
            None => Err(std::sync::mpsc::SendError(job)),
        }
    }

    pub(crate) fn close(&self) {
        self.0.lock().unwrap().take();
    }
}

#[derive(Clone)]
pub struct Job {
    pub trace: crate::request_log::Trace,
    pub session: String,
    pub images: Option<Arc<crate::image_identity::Images>>,
    pub tokens: Arc<Vec<i32>>,
    pub token_match: TokenMatch,
    pub max_new: usize,
    pub seed: u64,
    pub stop_ids: Arc<Vec<i32>>,
    pub cancel: Arc<AtomicBool>,
    pub events: UnboundedSender<Event>,
}
impl Job {
    pub fn prompt(&self) -> deepseek_ultrafast_kv_transfer::Prompt<'_> {
        deepseek_ultrafast_kv_transfer::Prompt::new(&self.tokens, self.spans(), self.token_match)
    }
    pub fn spans(&self) -> &[deepseek_ultrafast_kv_transfer::ImageSpan] {
        self.images.as_ref().map_or(&[], |v| &v.spans)
    }
    pub fn done(&self, finish: Finish, completion_tokens: usize) {
        self.trace.engine_finished(match finish { Finish::Stop => "stop", Finish::Length => "length", Finish::Cancelled => "cancelled" });
        let _ = self.events.send(Event::Done {
            finish,
            completion_tokens,
        });
    }
}
impl crate::request_queue::Request for Job {
    fn cancelled(&self) -> bool { self.cancel.load(std::sync::atomic::Ordering::Relaxed) }
    fn discard(self) { self.done(Finish::Cancelled, 0); }
}
#[derive(Debug)]
pub enum Event {
    Started {
        prompt_tokens: usize,
        cached_tokens: usize,
    },
    Tokens(Vec<i32>),
    Done {
        finish: Finish,
        completion_tokens: usize,
    },
}
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Finish {
    Stop,
    Length,
    Cancelled,
}

pub fn max_new_limit(n: usize, max_seq: usize) -> usize {
    max_seq
        .saturating_sub(n + 4 * MAX_M)
        .min(OUT_CAP - 4 * MAX_M)
}

#[cfg(test)]
mod tests {
    use super::*;


    #[test]
    fn closing_admission_drains_accepted_work_and_fences_retained_handles() {
        let (sender, receiver) = std::sync::mpsc::channel();
        let sender = JobSender::new(sender);
        let retained = sender.clone();
        let (events, _) = tokio::sync::mpsc::unbounded_channel();
        let job = Job {
            trace: Default::default(),
            session: "one".into(),
            images: None,
            tokens: Arc::new(vec![2, 3]),
            token_match: TokenMatch::Exact,
            max_new: 1,
            seed: 0,
            stop_ids: Arc::new(vec![0]),
            cancel: Arc::default(),
            events,
        };
        assert!(retained.send(job.clone()).is_ok());
        sender.close();
        assert!(retained.send(job).is_err());
        assert_eq!(receiver.recv().unwrap().session, "one");
        assert!(matches!(receiver.try_recv(), Err(std::sync::mpsc::TryRecvError::Disconnected)));
    }
    #[test]
    fn output_budget_reserves_speculative_headroom() {
        let context = 1048576;
        let headroom = 4 * MAX_M;
        assert_eq!(max_new_limit(1, context), 256000);
        let full_budget_prompt = context - 256000 - headroom;
        assert_eq!(max_new_limit(full_budget_prompt, context), 256000);
        assert_eq!(max_new_limit(full_budget_prompt + 1, context), 255999);
        assert_eq!(max_new_limit(4096, 8192), 4096 - headroom);
        assert_eq!(max_new_limit(context - headroom - 1, context), 1);
        assert_eq!(max_new_limit(context - headroom, context), 0);
        assert_eq!(max_new_limit(context, context), 0);
        assert_eq!(max_new_limit(context + 1, context), 0);
    }
}
