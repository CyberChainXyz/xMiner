package main

import "time"

const (
	// waitMinMargin is the least time to wake up before the expected end of a
	// batch. It covers the differences between batches.
	waitMinMargin = time.Millisecond
	waitMaxMargin = 20 * time.Millisecond
	// waitPollDelay is the delay between polls when a batch takes much longer
	// than expected.
	waitPollDelay = 100 * time.Microsecond
)

// batchWaiter waits for the end of a batch without keeping a CPU core busy, as
// the blocking OpenCL calls of many drivers do. It sleeps until shortly before
// the expected end, then it polls, so the GPU does not wait for a sleeping
// thread. All batches of a device have the same size, so the last ones tell how
// long the next one takes.
type batchWaiter struct {
	expected time.Duration // of a batch, 0 if unknown
	margin   time.Duration // how long before the expected end to wake up
}

// wait returns when done reports the end of the batch that was just started.
func (w *batchWaiter) wait(done func() (bool, error)) error {
	start := time.Now()
	w.margin = min(max(w.margin, waitMinMargin), waitMaxMargin)

	// A sleep is not worth it for a batch not much longer than the margin.
	slept := false
	if w.expected >= 2*w.margin {
		sleep := w.expected - w.margin
		time.Sleep(sleep)
		slept = true
		// Wake up earlier next time if the system woke this thread up late.
		// A single late wake-up is forgotten over the next batches.
		late := time.Since(start) - sleep
		w.margin = max(late+waitMinMargin, w.margin*3/4)
	} else {
		// Only a sleep measures the margin, so lower it slowly to sleep again
		// after a while. Otherwise one late wake-up ends the sleeps forever.
		w.margin = w.margin * 63 / 64
	}

	pollEnd := time.Now().Add(2 * w.margin)
	for polls := 1; ; polls++ {
		finished, err := done()
		if err != nil {
			return err
		}
		if finished {
			w.update(time.Since(start), slept && polls == 1)
			return nil
		}
		if time.Now().After(pollEnd) {
			time.Sleep(waitPollDelay)
		}
	}
}

// update sets the expected time from the time of the last batch. If the batch
// ended during the sleep its real time is unknown, only that it was shorter.
func (w *batchWaiter) update(elapsed time.Duration, overslept bool) {
	switch {
	case overslept:
		w.expected = w.expected * 9 / 10
	case w.expected == 0 || elapsed < w.expected:
		w.expected = elapsed
	default:
		// Grow slowly: to expect too much leaves the GPU idle, to expect too
		// little only costs a few polls.
		w.expected += (elapsed - w.expected) / 4
	}
}
