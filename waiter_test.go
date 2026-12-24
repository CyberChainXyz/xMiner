package main

import (
	"errors"
	"sort"
	"testing"
	"time"
)

// runBatches waits for n batches of the given length. It returns the mean time
// between the end of a batch and the end of its wait, and the polls per batch.
func runBatches(t *testing.T, w *batchWaiter, n int, length time.Duration) (late time.Duration, polls int) {
	t.Helper()
	for i := 0; i < n; i++ {
		end := clock() + length
		err := w.wait(func() (bool, error) {
			polls++
			return clock() >= end, nil
		})
		if err != nil {
			t.Fatal(err)
		}
		if clock() < end {
			t.Fatal("returned before the end of the batch")
		}
		late += clock() - end
	}
	return late / time.Duration(n), polls / n
}

// The clock must be much more exact than the margin of the waiter.
func TestClock(t *testing.T) {
	// typical step of a clock that is read all the time, without the outliers
	// of a busy machine
	step := func(now func() time.Duration) time.Duration {
		var steps []time.Duration
		for last, end := now(), clock()+200*time.Millisecond; clock() < end; {
			if t := now(); t != last {
				steps = append(steps, t-last)
				last = t
			}
		}
		sort.Slice(steps, func(i, j int) bool { return steps[i] < steps[j] })
		if len(steps) == 0 {
			return 0
		}
		return steps[len(steps)/2]
	}
	start := time.Now()
	exact, system := step(clock), step(func() time.Duration { return time.Since(start) })
	t.Logf("steps: clock %v, time.Now %v", exact, system)
	if exact <= 0 || exact > 100*time.Microsecond {
		t.Errorf("clock advances in steps of %v", exact)
	}

	// both clocks must run at the same speed
	start, begin := time.Now(), clock()
	time.Sleep(500 * time.Millisecond)
	if diff := time.Since(start) - (clock() - begin); diff.Abs() > 50*time.Millisecond {
		t.Errorf("clock differs by %v from time.Now after 500ms", diff)
	}

	for _, d := range []time.Duration{100 * time.Microsecond, 5 * time.Millisecond, 9 * time.Millisecond} {
		var total time.Duration
		for i := 0; i < 20; i++ {
			begin := clock()
			time.Sleep(d)
			total += clock() - begin
		}
		t.Logf("sleep of %v takes %v", d, total/20)
	}
}

func TestBatchWaiterSleeps(t *testing.T) {
	const length = 20 * time.Millisecond
	w := &batchWaiter{}
	runBatches(t, w, 10, length) // learn
	if w.expected < length*8/10 || w.expected > length*12/10 {
		t.Errorf("expected time is %v for batches of %v", w.expected, length)
	}
	late, polls := runBatches(t, w, 20, length)
	t.Logf("%v late, %d polls per batch, margin %v", late, polls, w.margin)
	// generous limit, the machine may be busy
	if late > 5*time.Millisecond {
		t.Errorf("%v late on average", late)
	}

	// as short as on a fast card
	w = &batchWaiter{}
	runBatches(t, w, 10, length/2)
	late, polls = runBatches(t, w, 40, length/2)
	t.Logf("%v batches: %v late, %d polls per batch, margin %v", length/2, late, polls, w.margin)
}

// When the batches get shorter the expected time must follow, although the
// real time of a batch that ends during the sleep is unknown.
func TestBatchWaiterAdapts(t *testing.T) {
	w := &batchWaiter{expected: 60 * time.Millisecond}
	runBatches(t, w, 25, 10*time.Millisecond)
	if w.expected > 20*time.Millisecond {
		t.Errorf("expected time is still %v", w.expected)
	}
	runBatches(t, w, 25, 40*time.Millisecond)
	if w.expected < 30*time.Millisecond {
		t.Errorf("expected time is only %v", w.expected)
	}
}

// One late wake-up must not end the sleeps forever for short batches.
func TestBatchWaiterRecovers(t *testing.T) {
	const length = 10 * time.Millisecond
	w := &batchWaiter{expected: length, margin: 9 * time.Millisecond}
	for i := 0; i < 100; i++ {
		runBatches(t, w, 1, length)
		// Check after every batch: on a busy machine the next sleep may be late again.
		if w.expected >= 2*w.margin {
			return
		}
	}
	t.Errorf("still no sleep: margin %v for batches of %v", w.margin, w.expected)
}

func TestBatchWaiterError(t *testing.T) {
	failed := errors.New("failed")
	w := &batchWaiter{}
	if err := w.wait(func() (bool, error) { return true, failed }); err != failed {
		t.Errorf("got %v", err)
	}
}
