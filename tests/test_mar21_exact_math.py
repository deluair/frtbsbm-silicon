"""Exact analytical and cross-binary parity tests for Basel MAR21 & MAR23 formulas.

Verifies across ALL THREE binaries (frtbsbm_arm64, frtbsbm_c, frtbsbm_c_simd)
and the pure-Python reference solver:
1. MAR21.4 + MAR21.6 intra/inter-bucket Delta & Vega quadratic forms (Low/Med/High)
2. MAR21.4(5)(b) negative-radical alternative specification fallback (Delta & Vega)
3. MAR21.5 curvature psi(x, y) sign indicator & per-scenario up/down tie-break
4. MAR21.7 binding scenario transitions (Low, Medium, High)
5. MAR21.56 / MAR21.79 OTHER_BUCKET simple-sum rule
6. MAR23.8 RRAO & Euler marginal capital attribution identity (normal, clipped, other)
7. Non-multiple-of-4 batch sizes & empirical FDIC+FRED multi-asset portfolio parity
"""
from __future__ import annotations

import math
import subprocess
from pathlib import Path

import numpy as np
import pytest

from frtbsbm.portfolio import build_empirical_batch
from frtbsbm.reference import run_reference
from frtbsbm.wire import (
    BucketSpec,
    EngineOutput,
    PortfolioBatch,
    RiskClassSpec,
    read_output,
    write_input,
)

ROOT = Path(__file__).resolve().parent.parent
BINARIES = [
    ROOT / "dist" / "frtbsbm_arm64",
    ROOT / "dist" / "frtbsbm_c",
    ROOT / "dist" / "frtbsbm_c_simd",
]


def _run_bin(binary: Path, batch: PortfolioBatch, tmp_path: Path, tag: str) -> EngineOutput:
    inp = write_input(tmp_path / f"{tag}_in.bin", batch)
    outp = tmp_path / f"{tag}_{binary.name}_out.bin"
    r = subprocess.run([str(binary), str(inp), str(outp)], capture_output=True, check=False)
    assert r.returncode == 0, f"{binary.name} failed with rc={r.returncode}: {r.stderr!r}"
    return read_output(outp)


def _assert_parity(o: EngineOutput, ref: EngineOutput, rtol: float = 1e-12, atol: float = 1e-11) -> None:
    np.testing.assert_allclose(o.sbm_scen, ref.sbm_scen, rtol=rtol, atol=atol)
    np.testing.assert_allclose(o.sbm_port, ref.sbm_port, rtol=rtol, atol=atol)
    np.testing.assert_allclose(o.sbm_rc_max, ref.sbm_rc_max, rtol=rtol, atol=atol)
    np.testing.assert_allclose(o.rrao, ref.rrao, rtol=rtol, atol=atol)
    np.testing.assert_allclose(o.total_sa, ref.total_sa, rtol=rtol, atol=atol)
    np.testing.assert_array_equal(o.binding_scen, ref.binding_scen)
    np.testing.assert_array_equal(o.alt_spec_mask, ref.alt_spec_mask)
    assert o.alt_spec_hits == ref.alt_spec_hits
    np.testing.assert_allclose(o.rc_delta, ref.rc_delta, rtol=rtol, atol=atol)
    np.testing.assert_allclose(o.rc_vega, ref.rc_vega, rtol=rtol, atol=atol)
    np.testing.assert_allclose(o.rc_curv, ref.rc_curv, rtol=rtol, atol=atol)
    np.testing.assert_allclose(o.euler_delta_p0, ref.euler_delta_p0, rtol=rtol, atol=atol)
    np.testing.assert_allclose(o.euler_vega_p0, ref.euler_vega_p0, rtol=rtol, atol=atol)
    np.testing.assert_allclose(o.euler_delta_mean, ref.euler_delta_mean, rtol=rtol, atol=atol)
    np.testing.assert_allclose(o.euler_vega_mean, ref.euler_vega_mean, rtol=rtol, atol=atol)


@pytest.mark.parametrize("binary", BINARIES, ids=lambda p: p.name)
def test_mar21_4_5b_negative_radical_fallback_delta_and_vega(binary: Path, tmp_path: Path) -> None:
    """Explicitly trigger MAR21.4(5)(b) in High scenario while Low & Med stay normal.

    Construction:
      2 buckets, each with 2 RFs, RW=1.0, intra-bucket rho=0.25, inter-bucket gamma=0.75.
      Bucket 0: WS = [+10, +10] -> S_0 = +20
      Bucket 1: WS = [-10, -10] -> S_1 = -20
      High scenario: rho_H = 0.3125 -> K_b^2 = 100 + 100 + 2*0.3125*100 = 262.5 (K_b = 16.20185 < 20)
      gamma_H = min(1, 1.25 * 0.75) = 0.9375
      Normal radical: 262.5 + 262.5 + 2*0.9375*(+20)*(-20) = 525 - 750 = -225 < 0  --> TRIGGER MAR21.4(5)(b)!
      Alt spec: S_0^alt = +K_0, S_1^alt = -K_1 -> Q_alt = 525 - 2*0.9375*262.5 = 32.8125 -> K_H = sqrt(32.8125)!
      Medium: rho_M = 0.25 -> K_b^2 = 250, gamma_M = 0.75 -> 500 - 600 = -100 < 0 --> TRIGGER MAR21.4(5)(b)!
      Low: rho_L = 0.1875 -> K_b^2 = 237.5, gamma_L = 0.5625 -> 475 - 450 = +25 >= 0 --> NORMAL BRANCH!
    """
    rho = np.array([[1.0, 0.25], [0.25, 1.0]])
    gamma = np.array([[1.0, 0.75], [0.75, 1.0]])
    b0 = BucketSpec(2, np.ones(2), rho)
    b1 = BucketSpec(2, np.ones(2), rho)
    rc = RiskClassSpec("EQ_TEST", [b0, b1], gamma, [b0, b1], gamma, [], np.zeros((0, 0)))

    s = np.array([[10.0, 10.0, -10.0, -10.0]])
    batch = PortfolioBatch(
        [rc], s, s.copy(),
        np.zeros((1, 0)), np.zeros((1, 0)), np.zeros((1, 0)), np.zeros((1, 0)),
        np.array([100.0]), np.array([200.0]),
    )
    ref = run_reference(batch)
    out = _run_bin(binary, batch, tmp_path, "alt5b")
    _assert_parity(out, ref)

    # Exact closed-form checks:
    # Low (normal): sqrt(475 - 450) = 5.0
    # Med (alt): sqrt(500 - 2*0.75*250) = sqrt(125)
    # High (alt): sqrt(525 - 2*0.9375*262.5) = sqrt(32.8125)
    assert abs(out.rc_delta[0, 0, 0] - 5.0) < 1e-12
    assert abs(out.rc_delta[0, 0, 1] - math.sqrt(125.0)) < 1e-12
    assert abs(out.rc_delta[0, 0, 2] - math.sqrt(32.8125)) < 1e-12
    assert out.binding_scen[0] == 1  # Medium binds!
    # Med (bit 1) + High (bit 2) triggered on BOTH Delta (bits 1,2) and Vega (bits 4,5)!
    assert out.alt_spec_mask[0] == ((0b110) | (0b110 << 3))
    assert out.alt_spec_hits == 4

    # Verify Euler's Theorem holds EXACTLY in the clipped MAR21.4(5)(b) binding scenario (Med)!
    ed_sum = float(np.dot(s[0], out.euler_delta_p0))
    ev_sum = float(np.dot(s[0], out.euler_vega_p0))
    assert abs(ed_sum - math.sqrt(125.0)) < 1e-12
    assert abs(ev_sum - math.sqrt(125.0)) < 1e-12
    # Check RRAO: 0.01*100 + 0.001*200 = 1.2
    assert abs(out.rrao[0] - 1.2) < 1e-12


@pytest.mark.parametrize("binary", BINARIES, ids=lambda p: p.name)
def test_mar21_5_curvature_psi_and_tiebreak(binary: Path, tmp_path: Path) -> None:
    """Explicitly verify MAR21.5 psi(x, y) sign indicator and MAR21.5(3)(a)(iii) tie-break."""
    rho2 = np.array([[1.0, 0.5], [0.5, 1.0]])
    gam2 = np.array([[1.0, 0.4], [0.4, 1.0]])
    b0 = BucketSpec(2, np.ones(2), rho2)
    b1 = BucketSpec(2, np.ones(2), rho2)
    dummy_d = BucketSpec(1, np.array([0.0]), np.array([[1.0]]))
    rc = RiskClassSpec("CURV_TEST", [dummy_d], np.array([[1.0]]), [], np.zeros((0, 0)), [b0, b1], gam2)

    # Set v0=0, sdelta=0 so CVR^+ = -vup and CVR^- = -vdn!
    # Portfolio 0:
    #   Bucket 0: CVR^+ = [-4, -5] (BOTH negative -> diag=0, psi=0 -> K_0^+ = 0, sum_u = -9)
    #             CVR^- = [-2, -3] (BOTH negative -> diag=0, psi=0 -> K_0^- = 0, sum_d = -5)
    #             Tie K_0^+ == K_0^- == 0! sum_d (-5) > sum_u (-9) -> MUST select downward (S_0 = -5)!
    #   Bucket 1: CVR^+ = [+10, -4] (mixed signs -> diag=100, psi=1 -> 100 + 2*r*(-40), sum_u = +6)
    #             CVR^- = [-3, -3]  (both neg -> K_1^- = 0, sum_d = -6)
    #             Selects upward: K_1 = sqrt(100 - 80*r), S_1 = +6!
    #   Inter-bucket: S_0 = -5, S_1 = +6 (mixed -> psi = 1 -> cross = 2*g*(-30)!)
    # Portfolio 1:
    #   Both buckets have S_0 < 0 and S_1 < 0 -> inter-bucket psi(S_0, S_1) = 0!
    v0 = np.zeros((2, 4))
    sd = np.zeros((2, 4))
    vup = np.array([
        [4.0, 5.0, -10.0, 4.0],    # CVR^+ = [-4, -5, +10, -4]
        [4.0, 5.0, 2.0, 3.0],      # CVR^+ = [-4, -5, -2, -3] (all neg!)
    ])
    vdn = np.array([
        [2.0, 3.0, 3.0, 3.0],      # CVR^- = [-2, -3, -3, -3]
        [1.0, 1.0, -1.0, 5.0],     # CVR^- = [-1, -1, +1, -5] -> K1^- = sqrt(max(0, 1 - 10r)) = 0, sum=-4
    ])
    batch = PortfolioBatch(
        [rc], np.zeros((2, 1)), np.zeros((2, 0)),
        v0, vup, vdn, sd, np.zeros(2), np.zeros(2),
    )
    ref = run_reference(batch)
    out = _run_bin(binary, batch, tmp_path, "curv_psi")
    _assert_parity(out, ref)

    # Exact closed-form check for Portfolio 0, Medium scenario (rho2=0.5, gam2=0.4):
    # K_0 = 0, S_0 = -5; K_1^2 = 100 + 2*0.5*(10)*(-4) = 60, S_1 = +6
    # Q_rc = 0 + 60 + 2*0.4*(-5)*(+6) = 60 - 24 = 36 -> C_M = 6.0!
    assert abs(out.rc_curv[0, 0, 1] - 6.0) < 1e-12
    # Portfolio 1: all K_b = 0 and S_0 < 0, S_1 < 0 -> psi(S_0, S_1) = 0 -> C = 0.0 (NOT +sqrt(2*g*S0*S1)!)
    np.testing.assert_allclose(out.rc_curv[1, 0], [0.0, 0.0, 0.0], atol=1e-14)


@pytest.mark.parametrize("binary", BINARIES, ids=lambda p: p.name)
def test_binding_scenario_transitions_low_med_high_and_other_bucket(binary: Path, tmp_path: Path) -> None:
    """Verify Low (0), Medium (1), and High (2) binding scenarios + MAR21.79 OTHER_BUCKET."""
    rho = np.array([[1.0, 0.6], [0.6, 1.0]])
    gamma = np.array([[1.0, 0.75, 0.0], [0.75, 1.0, 0.0], [0.0, 0.0, 1.0]])
    b0 = BucketSpec(2, np.ones(2), rho)
    b1 = BucketSpec(2, np.ones(2), rho)
    b_oth = BucketSpec(2, np.array([0.7, 0.7]), np.eye(2), is_other=True)
    rc = RiskClassSpec("TRANS", [b0, b1, b_oth], gamma, [], np.zeros((0, 0)), [], np.zeros((0, 0)))

    # Portfolio 0: Hedged intra-bucket [+10, -10, 0, 0, +2, -3] -> Low correlation binds.
    # Portfolio 1: Cross-bucket offset [+10, +10, -10, -10, +2, -3] -> Medium binds via MAR21.4(5)(b).
    # Portfolio 2: Directional [+10, +10, +10, +10, +2, -3] -> High correlation binds.
    rho25 = np.array([[1.0, 0.25], [0.25, 1.0]])
    rc2 = RiskClassSpec(
        "TRANS2",
        [BucketSpec(2, np.ones(2), rho25), BucketSpec(2, np.ones(2), rho25), b_oth],
        gamma, [], np.zeros((0, 0)), [], np.zeros((0, 0)),
    )
    s = np.array([
        [10.0, -10.0, 0.0, 0.0, 2.0, -3.0],    # Low binds!
        [10.0, 10.0, -10.0, -10.0, 2.0, -3.0], # Med binds (via MAR21.4(5)(b))!
        [10.0, 10.0, 10.0, 10.0, 2.0, -3.0],   # High binds!
    ])
    batch = PortfolioBatch(
        [rc2], s, np.zeros((3, 0)),
        np.zeros((3, 0)), np.zeros((3, 0)), np.zeros((3, 0)), np.zeros((3, 0)),
        np.zeros(3), np.zeros(3),
    )
    ref = run_reference(batch)
    out = _run_bin(binary, batch, tmp_path, "trans_oth")
    _assert_parity(out, ref)
    assert list(out.binding_scen) == [0, 1, 2]

    # Check OTHER_BUCKET contribution in Portfolio 0:
    # b0: rho_L = max(0.5-1, 0.75*0.25) = 0.1875 -> K_0^2 = 100 + 100 - 2*0.1875*100 = 162.5
    # b_oth: K_oth = |0.7*2| + |0.7*(-3)| = 1.4 + 2.1 = 3.5 -> K_oth^2 = 12.25
    # Total Low: sqrt(162.5 + 12.25) = sqrt(174.75)
    assert abs(out.rc_delta[0, 0, 0] - math.sqrt(174.75)) < 1e-12
    # Verify Euler identity on Portfolio 0 INCLUDING OTHER_BUCKET!
    assert abs(float(np.dot(s[0], out.euler_delta_p0)) - math.sqrt(174.75)) < 1e-12


@pytest.mark.parametrize("n_port", [1, 2, 3, 4, 5, 13, 40])
def test_empirical_batch_sizes_all_three_binaries(n_port: int, tmp_path: Path) -> None:
    """Verify exact numerical parity on real FDIC+FRED portfolios across odd & multi-batch sizes."""
    b_full, *_ = build_empirical_batch(max(n_port, 10))
    batch = PortfolioBatch(
        b_full.risk_classes,
        b_full.s_delta[:n_port], b_full.s_vega[:n_port],
        b_full.curv_v0[:n_port], b_full.curv_vup[:n_port],
        b_full.curv_vdn[:n_port], b_full.curv_sdelta[:n_port],
        b_full.rrao_exotic[:n_port], b_full.rrao_other[:n_port],
        b_full.rrao_exotic_rw, b_full.rrao_other_rw,
    )
    ref = run_reference(batch)
    for binary in BINARIES:
        out = _run_bin(binary, batch, tmp_path, f"emp_{n_port}")
        _assert_parity(out, ref, rtol=1e-12, atol=1e-9)


@pytest.mark.parametrize("binary", BINARIES, ids=lambda p: p.name)
def test_curvature_per_scenario_direction_flip(binary: Path, tmp_path: Path) -> None:
    """MAR21.5(3)(a): upward vs downward selection differs between Low and High scenarios.

    Bucket with rho2 = 0.6 -> rho_L = 0.45, rho_M = 0.60, rho_H = 0.75:
      CVR^+ = [+10, -6]  -> K_b^+ = sqrt(100 - 120*r): Low = sqrt(46) = 6.782, High = sqrt(10) = 3.162.
      CVR^- = [+3.8, +3.8] -> K_b^- = sqrt(28.88*(1+r)): Low = 6.471 (< K^+, upward selected),
                                                         High = 7.109 (> K^+, downward selected).
    """
    rho2 = np.array([[1.0, 0.6], [0.6, 1.0]])
    b0 = BucketSpec(2, np.ones(2), rho2)
    dummy_d = BucketSpec(1, np.array([0.0]), np.array([[1.0]]))
    rc = RiskClassSpec("FLIP", [dummy_d], np.array([[1.0]]), [], np.zeros((0, 0)), [b0], np.array([[1.0]]))

    batch = PortfolioBatch(
        [rc], np.zeros((1, 1)), np.zeros((1, 0)),
        np.zeros((1, 2)),
        np.array([[-10.0, 6.0]]),   # CVR^+ = [+10, -6]
        np.array([[-3.8, -3.8]]),   # CVR^- = [+3.8, +3.8]
        np.zeros((1, 2)),
        np.zeros(1), np.zeros(1),
    )
    ref = run_reference(batch)
    out = _run_bin(binary, batch, tmp_path, "curv_flip")
    _assert_parity(out, ref)
    assert abs(out.rc_curv[0, 0, 0] - math.sqrt(46.0)) < 1e-12      # Low picked UPWARD
    assert abs(out.rc_curv[0, 0, 2] - math.sqrt(50.54)) < 1e-12     # High picked DOWNWARD


@pytest.mark.parametrize("binary", BINARIES, ids=lambda p: p.name)
def test_4_portfolio_homogeneous_and_mixed_clipped_euler(binary: Path, tmp_path: Path) -> None:
    """Exercise both fn_euler4_rc fast path (with OTHER_BUCKET) and mixed-clipped 4-lane batch."""
    rho = np.array([[1.0, 0.25], [0.25, 1.0]])
    gamma = np.array([[1.0, 0.75, 0.0], [0.75, 1.0, 0.0], [0.0, 0.0, 1.0]])
    b0 = BucketSpec(2, np.array([0.5, 0.5]), rho)
    b1 = BucketSpec(2, np.array([0.5, 0.5]), rho)
    b_oth = BucketSpec(2, np.array([0.7, 0.7]), np.eye(2), is_other=True)
    rc = RiskClassSpec("MIX4", [b0, b1, b_oth], gamma, [], np.zeros((0, 0)), [], np.zeros((0, 0)))

    # Batch 0 (ports 0..3): all 4 bind High (exercises fn_euler4_rc fast path + p0 + OTHER_BUCKET!)
    # Batch 1 (ports 4..7): lane0=Low, lane1=MAR21.4(5)(b) Med, lane2=High, lane3=All-Zero!
    s = np.array([
        [10.0, 8.0, 6.0, 4.0, 2.0, -3.0],
        [12.0, 9.0, 5.0, 7.0, -1.0, 4.0],
        [7.0, 11.0, 8.0, 3.0, 5.0, 0.0],
        [9.0, 6.0, 4.0, 10.0, -2.0, -1.0],
        [10.0, -10.0, 0.0, 0.0, 1.0, -1.0],
        [20.0, 20.0, -20.0, -20.0, 1.0, -2.0],
        [8.0, 8.0, 8.0, 8.0, 2.0, 2.0],
        [0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
    ])
    batch = PortfolioBatch(
        [rc], s, np.zeros((8, 0)),
        np.zeros((8, 0)), np.zeros((8, 0)), np.zeros((8, 0)), np.zeros((8, 0)),
        np.zeros(8), np.zeros(8),
    )
    ref = run_reference(batch)
    out = _run_bin(binary, batch, tmp_path, "mix4")
    _assert_parity(out, ref)
    assert list(out.binding_scen[:4]) == [2, 2, 2, 2]
    assert list(out.binding_scen[4:7]) == [0, 1, 2]
    assert out.total_sa[7] == 0.0
    assert out.alt_spec_hits == 2  # port 5 Med + High


@pytest.mark.parametrize("binary", BINARIES, ids=lambda p: p.name)
def test_floored_bucket_euler_exact_zero_intra_derivative(binary: Path, tmp_path: Path) -> None:
    """When Q_b <= 0 is floored at K_b = 0, d(K_b^2)/d(WS) == 0 (only g_b / K_rc remains).

    Tests BOTH single-portfolio per-lane Euler (N=1) AND homogeneous 4-portfolio NEON
    fast-path Euler (N=4), plus real empirical stress Portfolio 6083!
    """
    # Base corr is valid PSD; in High scenario (min(1, 1.25*r)), off-diagonals become
    # (1.0, 1.0, 0.25), whose quadratic form on WS = [20, -10, -10] is:
    #   400 + 100 + 100 + 2*(1*(-200) + 1*(-200) + 0.25*(+100)) = 600 - 750 = -150 < 0 -> K_0 = 0!
    rho_base = np.array([
        [1.0, 0.85, 0.85],
        [0.85, 1.0, 0.20],
        [0.85, 0.20, 1.0],
    ])
    b0 = BucketSpec(3, np.array([1.0, 1.0, 1.0]), rho_base)
    b1 = BucketSpec(1, np.array([1.0]), np.array([[1.0]]))
    gamma = np.array([[1.0, 0.5], [0.5, 1.0]])
    rc = RiskClassSpec("FLOOR_EUL", [b0, b1], gamma, [], np.zeros((0, 0)), [], np.zeros((0, 0)))

    # Bucket 0: WS = [20, -9, -9] -> S_0 = +2, Q_0^(H) = 400+81+81 + 2*(-180 - 180 + 0.25*81) = 562 - 679.5 = -117.5 < 0!
    # Bucket 1: WS = [200] -> S_1 = +200, K_1 = 200
    # High inter-bucket: g_H = 0.625 -> Q_rc = 0 + 40000 + 2*0.625*2*200 = 40500 -> K_rc = sqrt(40500) (High binds!)
    # Low:  Q_0^(L) = 562 + 2*(0.7*(-360) + 0.15*81) = 82.3, g_L = 0.375 -> 82.3 + 40000 + 300 = 40382.3 < 40500!
    # Exact Euler for Bucket 0 (floored): dK_rc/ds_k = 1.0 * (0.625 * 200) / sqrt(40500) = 125.0 / sqrt(40500) for ALL k=0,1,2!
    row = np.array([20.0, -9.0, -9.0, 200.0])
    for n_lanes in (1, 4):
        s = np.tile(row, (n_lanes, 1))
        batch = PortfolioBatch(
            [rc], s, np.zeros((n_lanes, 0)),
            np.zeros((n_lanes, 0)), np.zeros((n_lanes, 0)),
            np.zeros((n_lanes, 0)), np.zeros((n_lanes, 0)),
            np.zeros(n_lanes), np.zeros(n_lanes),
        )
        ref = run_reference(batch)
        out = _run_bin(binary, batch, tmp_path, f"floor_eul_{n_lanes}")
        _assert_parity(out, ref)

        k_rc = math.sqrt(40500.0)
        assert out.binding_scen[0] == 2  # High binds
        assert abs(out.rc_delta[0, 0, 2] - k_rc) < 1e-12
        # Bucket 0 floored: every RF derivative is strictly g_0 / K_rc (NO R*WS!)
        expected_b0 = (0.625 * 200.0) / k_rc
        np.testing.assert_allclose(out.euler_delta_p0[:3], [expected_b0] * 3, rtol=1e-12)
        np.testing.assert_allclose(out.euler_delta_mean[:3], [expected_b0] * 3, rtol=1e-12)
        # Euler's theorem holds to machine epsilon!
        assert abs(float(np.dot(row, out.euler_delta_p0)) - k_rc) / k_rc < 1e-14

    # Also verify real empirical stress Portfolio 6083 directly across all 3 binaries!
    b_full, *_ = build_empirical_batch(6084)
    p6083 = PortfolioBatch(
        b_full.risk_classes,
        b_full.s_delta[6083:6084], b_full.s_vega[6083:6084],
        b_full.curv_v0[6083:6084], b_full.curv_vup[6083:6084],
        b_full.curv_vdn[6083:6084], b_full.curv_sdelta[6083:6084],
        b_full.rrao_exotic[6083:6084], b_full.rrao_other[6083:6084],
        b_full.rrao_exotic_rw, b_full.rrao_other_rw,
    )
    ref6083 = run_reference(p6083)
    out6083 = _run_bin(binary, p6083, tmp_path, "p6083")
    _assert_parity(out6083, ref6083, rtol=1e-12, atol=1e-9)
    bs = int(out6083.binding_scen[0])
    d_true = float(np.sum(out6083.rc_delta[0, :, bs]))
    d_eul = float(np.dot(p6083.s_delta[0], out6083.euler_delta_p0))
    assert abs(d_eul - d_true) / d_true < 1e-13


@pytest.mark.parametrize("binary", BINARIES, ids=lambda p: p.name)
def test_mar21_99_faq2_csr_curvature_cap(binary: Path, tmp_path: Path) -> None:
    """Verify exact MAR21.99 FAQ2 capped downward CSR RW across all 4 engines.

    Case 0: Pure linear credit bond floored at 0 spread (oas=0.01 < rw_up=0.05 -> rw_dn=0.01)
            must yield CVR^+ == 0 and CVR^- == 0 (ZERO artificial curvature!).
    Case 1: Short credit option (negative convexity) with rw_up=0.05 uncapped and rw_dn=0.01 capped
            must match exact analytical CVR^+ (using rw_up) and CVR^- (using rw_dn).
    """
    dummy_d = BucketSpec(1, np.array([0.0]), np.array([[1.0]]))
    curv_b = BucketSpec(
        1,
        np.array([0.05]),
        np.array([[1.0]]),
        rw_dn=np.array([0.01]),
    )
    rc = RiskClassSpec("CSR_FAQ2", [dummy_d], np.array([[1.0]]), [], np.zeros((0, 0)), [curv_b], np.array([[1.0]]))

    # Port 0: pure linear V(s) = 100 - 500*(s - 0.01) -> v_up(0.06)=75, v_dn(0.00)=105, s_lin=-500
    # Port 1: linear + short-option convexity (-2000 * ds^2) ->
    #   v_up = 75 - 2000*(0.05^2) = 70.0 -> CVR^+ = -(70 - 100 - 0.05*(-500)) = +5.0
    #   v_dn = 105 - 2000*(0.01^2) = 104.8 -> CVR^- = -(104.8 - 100 + 0.01*(-500)) = +0.2
    batch = PortfolioBatch(
        [rc],
        np.zeros((2, 1)),
        np.zeros((2, 0)),
        np.array([[100.0], [100.0]]),
        np.array([[75.0], [70.0]]),
        np.array([[105.0], [104.8]]),
        np.array([[-500.0], [-500.0]]),
        np.zeros(2),
        np.zeros(2),
    )
    ref = run_reference(batch)
    out = _run_bin(binary, batch, tmp_path, "faq2")
    _assert_parity(out, ref)
    np.testing.assert_allclose(out.rc_curv[0, 0], [0.0, 0.0, 0.0], atol=1e-13)
    np.testing.assert_allclose(out.rc_curv[1, 0], [5.0, 5.0, 5.0], rtol=1e-12)


def test_mar21_topology_compliance() -> None:
    """Verify MAR21.8 single GIRR curvature/ccy, MAR21.13 prescribed vega tenors, MAR21.83 commodity rho."""
    from frtbsbm.portfolio import build_mar21_topology

    rcs, _d_labels, v_labels = build_mar21_topology()
    girr_rc = rcs[0]
    com_rc = rcs[3]

    # MAR21.8: exactly 1 curvature risk factor per currency (4 currencies -> 4 buckets x 1 RF)
    assert len(girr_rc.curv_buckets) == 4
    assert all(b.rf_count == 1 for b in girr_rc.curv_buckets)

    # MAR21.8 & MAR21.13: all vega option maturities strictly in {0.5, 1, 3, 5, 10} (NO 2Y!)
    allowed_maturities = {"0.5Y", "1Y", "3Y", "5Y", "10Y"}
    for lbl in v_labels:
        mat = lbl.split(":")[-1]
        assert mat in allowed_maturities, f"Non-prescribed vega maturity in {lbl}"

    # MAR21.83: same commodity grade/delivery location, different tenor -> rho = 0.99 (NO 0.999 basis penalty!)
    for b in com_rc.delta_buckets:
        assert abs(b.rho[0, 1] - 0.99) < 1e-15
        assert abs(b.rho[2, 3] - 0.99) < 1e-15
        # Different delivery location & same tenor -> r_cty * 0.999
        assert b.rho[0, 2] < 0.99


