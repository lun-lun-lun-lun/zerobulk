"""Unit tests for all ZeroBulk core engines and multi-domain physical benchmarks."""

import numpy as np
import torch

from zerobulk.core import (
    EventDrivenCliffordSpikingCore,
    Int16FixedPointCliffordKernel,
    ZeroBulk1DClassifier,
    ZeroBulk1DNumPyKernel,
    ZeroBulk1DRegressor,
    ZeroBulk2DClassifier,
    ZeroBulk2DNumPyKernel,
    ZeroBulk2DRegressor,
    ZeroBulkCableNumPyKernel,
    ZeroBulkCableSurrogate,
    impedance_gated_mask_and_inpaint,
)
from zerobulk.domains.extra_wave_domains import simulate_cardiac_afib_batch, simulate_tokamak_mhd_batch
from zerobulk.domains.neuron_surrogate import simulate_hodgkin_huxley_cable_batch
from zerobulk.domains.rf_radar import simulate_rf_radar_batch
from zerobulk.domains.seismology import simulate_seismic_array_batch
from zerobulk.domains.tactile_skin import simulate_tactile_skin_batch
from zerobulk.domains.wave_imaging import simulate_ultrasound_probe_batch


def test_1d_circular_and_iq_zero_bulk_cores():
    # Circular ring (EMG / Tokamak)
    m_ring = ZeroBulk1DClassifier(6, n_sensors=8, n_bands=6, circular=True)
    bulk_p, bnd_p = m_ring.count_bulk_and_boundary()
    assert bulk_p == 0 and bnd_p > 0
    out = m_ring(torch.randn(2, 32, 8))
    assert out.shape == (2, 6)

    # Circular shift-invariant harmonic ring classifier must be strictly invariant to circular rolls!
    m_ring_inv = ZeroBulk1DClassifier(6, n_sensors=8, n_bands=6, circular=True, ring_harmonic=True)
    m_ring_inv.eval()
    assert m_ring_inv.count_bulk_and_boundary()[0] == 0
    x_ring = torch.randn(2, 24, 8)
    with torch.no_grad():
        y0 = m_ring_inv(x_ring)
        y1 = m_ring_inv(torch.roll(x_ring, shifts=3, dims=-1))
    torch.testing.assert_close(y0, y1, atol=1e-4, rtol=1e-4)

    # Time-of-Flight depth-gated 1D regressor (ultrasound)
    m_tof = ZeroBulk1DRegressor(2, n_sensors=16, n_bands=4, use_tof_gates=True)
    assert m_tof.count_bulk_and_boundary()[0] == 0
    assert m_tof(torch.randn(2, 32, 16)).shape == (2, 2)

    # Complex I/Q phased-array radar
    m_iq = ZeroBulk1DClassifier(4, n_sensors=16, n_bands=6, circular=False)
    out_iq = m_iq(torch.randn(2, 24, 2, 16))
    assert out_iq.shape == (2, 4)

    # Pure-NumPy 1D kernel matches PyTorch numerically
    k1 = ZeroBulk1DNumPyKernel(m_ring.bulk, n_sensors=8)
    x = torch.randn(1, 16, 8)
    pt_out = m_ring.bulk.forward_trajectory(x)
    for t in range(16):
        s_np, b_np = k1.step_sample(x[0, t].numpy())
    np.testing.assert_allclose(s_np, pt_out["s"][0].numpy(), atol=1e-4)
    np.testing.assert_allclose(b_np, pt_out["b"][0].numpy(), atol=1e-4)


def test_2d_vector_mode_and_impedance_inpaint():
    # 2-channel vector input (Seismology vx, vy) & 3-channel (Tactile pressure + shear)
    m2_vec = ZeroBulk2DRegressor(2, n_bands=4)
    assert m2_vec.count_bulk_and_boundary()[0] == 0
    assert m2_vec(torch.randn(2, 10, 2, 12, 12)).shape == (2, 2)

    m2_tac = ZeroBulk2DClassifier(4, n_bands=4, global_only=True)
    assert m2_tac(torch.randn(2, 10, 3, 16, 16)).shape == (2, 4)

    # Impedance-gated inpainting repairs dead zero electrode cleanly
    x = torch.ones(1, 8, 8, 8)
    x[:, :, 4, 4] = 0.0
    alive = torch.ones(1, 1, 8, 8)
    alive[:, :, 4, 4] = 0.0
    repaired = impedance_gated_mask_and_inpaint(x, alive_mask=alive)
    assert float(repaired[0, 0, 4, 4]) > 0.99


def test_neuromorphic_int16_and_event_driven_and_cable_surrogate():
    m2 = ZeroBulk2DClassifier(4, n_bands=4)
    k_fp32 = ZeroBulk2DNumPyKernel(m2.bulk, 8, 8)
    k_i16 = Int16FixedPointCliffordKernel(m2.bulk, 8, 8)

    rng = np.random.default_rng(0)
    seq = rng.normal(0.0, 0.25, size=(12, 8, 8)).astype(np.float32)
    for t in range(12):
        s_f, _, _, b_f = k_fp32.step_frame(seq[t])
        s_q, b_q = k_i16.step_frame_float(seq[t])
    # Int16 fixed-point must match float32 closely!
    corr = np.corrcoef(s_f.ravel(), s_q.ravel())[0, 1]
    assert corr > 0.995, f"Int16 correlation too low: {corr}"
    assert k_i16.sram_bytes() < 4096

    # Event-driven sparse core must save compute on sparse spikes
    ev = EventDrivenCliffordSpikingCore(m2.bulk, 16, 16, active_thresh=0.08)
    sparse_in = np.zeros((16, 16), dtype=np.float32)
    sparse_in[8, 8] = 0.8
    _, frac = ev.step_sparse_events(sparse_in)
    assert 0.0 < frac < 0.15

    # Cable PDE surrogate has 0 bulk params & <1000 total params, and NumPy kernel matches PyTorch!
    surr = ZeroBulkCableSurrogate(n_compartments=16, n_scales=6, hidden=16)
    surr.eval()
    bp, bnd = surr.count_bulk_and_boundary()
    assert bp == 0 and bnd < 1000
    x_hh = torch.randn(2, 20, 16)
    with torch.no_grad():
        y_pt = surr(x_hh)
    assert y_pt.shape == (2, 20)
    k_cable = ZeroBulkCableNumPyKernel(surr)
    y_np = k_cable.run_trial(x_hh[0].numpy())
    corr_c = np.corrcoef(y_pt[0].numpy(), y_np)[0, 1]
    assert corr_c > 0.9995, f"Cable NumPy kernel mismatch: corr={corr_c}"


def test_all_domain_simulators_smoke():
    assert simulate_tactile_skin_batch(8)["X"].shape == (8, 12, 3, 16, 16)
    assert simulate_ultrasound_probe_batch(6)["X"].shape == (6, 64, 16)
    assert simulate_rf_radar_batch(8)["X"].shape == (8, 32, 2, 16)
    s_d = simulate_seismic_array_batch(6)
    assert s_d["X"].shape == (6, 24, 2, 12, 12) and s_d["y_azim"].shape == (6, 2)
    hh, ms = simulate_hodgkin_huxley_cable_batch(4, n_ms=30)
    assert hh["V_soma"].shape == (4, 30) and ms > 0
    assert simulate_cardiac_afib_batch(8)["X"].shape == (8, 14, 8, 8)
    assert simulate_tokamak_mhd_batch(6)["X"].shape == (6, 32, 16)
