"""Regression tests: spike amplitudes must be scaled with gains AND offsets.

`SpikeAmplitudeNode.__init__` set both `_gains` and `_offsets` from
`recording.get_channel_gains()`, so `compute()` returned
``trace * gain + gain`` instead of ``trace * gain + offset``. Every amplitude was
biased by ``gain - offset`` per channel whenever ``return_in_uV=True`` on a
recording carrying scaling.

Why it survived: the error vanishes when the offset is 0, and on recordings where
the gain is also 1.0 it reduces to a constant +1.0 in arbitrary units. These
tests therefore use a gain and an offset that differ from each other and from
1 and 0.

Deliberately unit tests of the node rather than analyzer-level tests: `compute()`
takes traces and peaks directly, so the assertion is exact and needs neither a
probe nor a `SortingAnalyzer`.
"""

import numpy as np
import pytest

from spikeinterface.core import NumpyRecording, NumpySorting
from spikeinterface.core.node_pipeline import SpikeRetriever
from spikeinterface.postprocessing.spike_amplitudes import SpikeAmplitudeNode


GAIN = 6.29425  # a real MaxWell gain, so the numbers look like production
OFFSET = -1288.0  # distinct from GAIN, and negative, so a sign error cannot hide
FS = 30000.0
NUM_CHANNELS = 4


def _recording(gain=GAIN, offset=OFFSET, num_samples=1000):
    rng = np.random.default_rng(0)
    traces = rng.normal(0.0, 50.0, size=(num_samples, NUM_CHANNELS)).astype("float32")
    recording = NumpyRecording([traces], sampling_frequency=FS)
    recording.set_channel_gains(gain)
    recording.set_channel_offsets(offset)
    return recording, traces


def _node(recording, return_in_uV=True):
    sorting = NumpySorting.from_samples_and_labels(
        [np.array([100, 300, 500])], [np.array([0, 0, 1])], sampling_frequency=FS
    )
    unit_ids = sorting.unit_ids
    # 0.105 takes the per-unit channel from a `main_channel_id` property on the
    # sorting; `extremum_channel_inds` is deprecated and removed in 0.106.
    channel_ids = recording.channel_ids
    sorting.set_property(
        "main_channel_id", [channel_ids[index % NUM_CHANNELS] for index in range(len(unit_ids))]
    )
    retriever = SpikeRetriever(sorting, recording, channel_from_template=True)
    return SpikeAmplitudeNode(
        recording,
        parents=[retriever],
        return_output=True,
        peak_shifts={unit_id: 0 for unit_id in unit_ids},
        return_in_uV=return_in_uV,
    )


def _peaks(sample_indices, channel_indices, unit_indices):
    dtype = [("sample_index", "int64"), ("channel_index", "int64"), ("unit_index", "int64")]
    peaks = np.zeros(len(sample_indices), dtype=dtype)
    peaks["sample_index"] = sample_indices
    peaks["channel_index"] = channel_indices
    peaks["unit_index"] = unit_indices
    return peaks


def test_offsets_come_from_get_channel_offsets():
    """The regression itself, stated directly."""

    recording, _ = _recording()
    node = _node(recording)

    np.testing.assert_array_equal(node._gains, recording.get_channel_gains())
    np.testing.assert_array_equal(node._offsets, recording.get_channel_offsets())
    # With GAIN != OFFSET, taking offsets from get_channel_gains() cannot pass.
    assert not np.array_equal(node._offsets, recording.get_channel_gains())


def test_compute_applies_gain_and_offset():
    """An amplitude must equal ``trace * gain + offset`` at its own sample."""

    recording, traces = _recording()
    node = _node(recording)

    samples = np.array([100, 250, 400, 600, 900])
    channels = np.array([0, 1, 2, 3, 0])
    peaks = _peaks(samples, channels, np.zeros(len(samples), dtype="int64"))

    amplitudes = node.compute(traces, peaks)
    expected = traces[samples, channels] * GAIN + OFFSET
    np.testing.assert_allclose(amplitudes, expected, rtol=1e-5, atol=1e-4)


def test_offset_shifts_the_result():
    """Changing ONLY the offset must move every amplitude by exactly that much.

    This is the property the bug destroyed: it made the result depend on the gain
    twice and ignore the offset entirely, so the offset had no effect at all.
    """

    samples = np.array([100, 250, 400])
    channels = np.array([0, 1, 2])
    peaks = _peaks(samples, channels, np.zeros(len(samples), dtype="int64"))

    recording_a, traces = _recording(offset=OFFSET)
    recording_b, _ = _recording(offset=OFFSET + 500.0)

    amplitudes_a = _node(recording_a).compute(traces, peaks)
    amplitudes_b = _node(recording_b).compute(traces, peaks)

    np.testing.assert_allclose(amplitudes_b - amplitudes_a, 500.0, rtol=1e-5, atol=1e-4)


def test_zero_offset_is_where_the_bug_hid():
    """With offset 0 the buggy code was wrong by exactly +gain. Pin that down."""

    recording, traces = _recording(offset=0.0)
    node = _node(recording)

    samples = np.array([100, 250, 400])
    channels = np.array([0, 1, 2])
    peaks = _peaks(samples, channels, np.zeros(len(samples), dtype="int64"))

    amplitudes = node.compute(traces, peaks)
    expected = traces[samples, channels] * GAIN
    np.testing.assert_allclose(amplitudes, expected, rtol=1e-5, atol=1e-4)
    # The buggy result would have been offset by +GAIN on every spike.
    assert not np.allclose(amplitudes, expected + GAIN, rtol=1e-5, atol=1e-4)


def test_unscaled_path_is_untouched():
    """`return_in_uV=False` must still bypass scaling entirely."""

    recording, traces = _recording()
    node = _node(recording, return_in_uV=False)
    assert node._gains is None and node._offsets is None

    samples = np.array([100, 250])
    channels = np.array([0, 1])
    peaks = _peaks(samples, channels, np.zeros(len(samples), dtype="int64"))

    amplitudes = node.compute(traces, peaks)
    np.testing.assert_array_equal(amplitudes, traces[samples, channels])
