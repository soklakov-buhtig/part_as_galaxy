import numpy as np
import json
from pathlib import Path

DATA_DIR = Path(__file__).resolve().parent

def build_domain_grid(R0_fm, N=24, box_scale=2.2, z_scale=1.0):
    """Строит локальный 3D-домен (при z_scale < 1 — сплюснутый диск по оси Z)."""
    L_half = float(R0_fm) * float(box_scale)
    Z_half = L_half * float(z_scale)
    lin_xy = np.linspace(-L_half, L_half, int(N))
    lin_z = np.linspace(-Z_half, Z_half, int(N))
    dx = float(lin_xy[1] - lin_xy[0])
    dz = float(lin_z[1] - lin_z[0])
    X, Y, Z = np.meshgrid(lin_xy, lin_xy, lin_z, indexing="ij")
    r_ell = np.sqrt(X**2 + Y**2 + (Z / max(float(z_scale), 1e-3))**2)
    r_max = 0.85 * L_half
    mask = np.where(
        r_ell < r_max,
        np.exp(-((np.maximum(r_ell - 0.75 * r_max, 0.0) / (0.15 * r_max)) ** 2)),
        0.0,
    )
    return {
        "X": X, "Y": Y, "Z": Z, "dx": dx, "dz": dz, "dV": dx * dx * dz,
        "L_half": L_half, "Z_half": Z_half, "z_scale": float(z_scale),
        "mask": mask, "boundary_mask": mask,
    }



def _single_elliptic_torus(X, Y, Z, R_maj, R_min, sigma, m_tor, n_pol, phase_offset=0.0):
    phi = np.arctan2(Y, X)
    r_ell = (R_maj * R_min) / np.sqrt((R_min * np.cos(phi)) ** 2 + (R_maj * np.sin(phi)) ** 2 + 1e-12)
    rho = np.sqrt(X ** 2 + Y ** 2)
    d_core = np.sqrt((rho - r_ell) ** 2 + Z ** 2)
    theta = np.arctan2(Z, rho - r_ell)
    amp = np.exp(-0.5 * (d_core / max(sigma, 1e-4)) ** 2)
    return amp * np.exp(1j * (float(m_tor) * phi + float(n_pol) * theta + float(phase_offset)))


def init_borromean_proton_field(grid, R0_fm=0.841, aspect=1.22, signs=(1, 1, -1)):
    """Инициализирует 3D-поле протона из трёх взаимно ортогональных эллиптических торов Борромео (ppm)."""
    X, Y, Z, mask = grid["X"], grid["Y"], grid["Z"], grid["mask"]
    R_base = float(R0_fm) * 0.65
    R_maj = R_base * float(aspect)
    R_min = R_base / float(aspect)
    sigma = float(R0_fm) * 0.22

    s1, s2, s3 = signs
    psi_xy = _single_elliptic_torus(X, Y, Z, R_maj, R_min, sigma, s1, s1, 0.0)
    psi_yz = _single_elliptic_torus(Y, Z, X, R_maj, R_min, sigma, s2, s2, 2.0 * np.pi / 3.0)
    psi_zx = _single_elliptic_torus(Z, X, Y, R_maj, R_min, sigma, s3, s3, 4.0 * np.pi / 3.0)

    psi = (psi_xy + psi_yz + psi_zx) * mask
    m_amp = float(np.max(np.abs(psi)))
    if m_amp > 0:
        psi = psi / m_amp
    return psi.astype(np.complex128)

def init_trefoil_proton_field(grid, R0_fm=0.841, lobe_amp=0.45, phase_t=0.0):
    """Инициализирует 3D-поле единого трёхлепесткового протона (ppm)."""
    X, Y, Z, mask = grid["X"], grid["Y"], grid["Z"], grid["mask"]
    R_base = float(R0_fm) * 0.55
    sigma = float(R0_fm) * 0.24

    t_c = np.linspace(0.0, 2.0 * np.pi, 180, endpoint=False)
    xc = R_base * (np.sin(t_c + phase_t) + lobe_amp * np.sin(2.0 * (t_c + phase_t)))
    yc = R_base * (np.cos(t_c + phase_t) - lobe_amp * np.cos(2.0 * (t_c + phase_t)))
    zc = R_base * (-np.sin(3.0 * (t_c + phase_t)))

    pts = np.stack([X.ravel(), Y.ravel(), Z.ravel()], axis=1)
    curve = np.stack([xc, yc, zc], axis=1)
    dist2 = np.sum((pts[:, None, :] - curve[None, :, :]) ** 2, axis=2)
    idx_min = np.argmin(dist2, axis=1)
    d_core = np.sqrt(dist2[np.arange(len(pts)), idx_min]).reshape(X.shape)
    t_near = t_c[idx_min].reshape(X.shape)

    amp = np.exp(-0.5 * (d_core / max(sigma, 1e-4)) ** 2) * mask
    phase = 2.0 * t_near + 3.0 * np.arctan2(Z, np.sqrt(X**2 + Y**2) + 1e-6)
    return (amp * np.exp(1j * phase)).astype(np.complex128)


def init_torus_lepton_field(grid, R0_fm=386.16, m_tor=2, n_pol=5, phase_t=0.0):
    """Инициализирует 3D-поле тороидально-полоидального вихря лептона (m, n)."""
    X, Y, Z, mask = grid["X"], grid["Y"], grid["Z"], grid["mask"]
    sigma = float(R0_fm) * 0.28
    rho = np.sqrt(X**2 + Y**2)
    d_core = np.sqrt((rho - float(R0_fm)) ** 2 + Z**2)
    phi = np.arctan2(Y, X)
    theta = np.arctan2(Z, rho - float(R0_fm))

    amp = np.exp(-0.5 * (d_core / max(sigma, 1e-4)) ** 2) * mask
    phase = float(m_tor) * phi + float(n_pol) * theta + float(phase_t)
    return (amp * np.exp(1j * phase)).astype(np.complex128)

def init_virgo_cluster_field(grid, R0_kpc=2000.0, data_file="virgo_cluster.json", phase_t=0.0):
    """Строит 3D-поле Скопления Девы из файла данных (гладкие трёхосные субкластеры без трубок)."""
    X, Y, Z, mask = grid["X"], grid["Y"], grid["Z"], grid["mask"]
    cfg_path = DATA_DIR / data_file
    with open(cfg_path, "r", encoding="utf-8") as f:
        cfg = json.load(f)

    ref_r = float(cfg.get("virial_radius_kpc", 2000.0))
    scale = float(R0_kpc) / max(ref_r, 1e-6)

    psi = np.zeros_like(X, dtype=np.complex128)
    for sub in cfg["subclusters"]:
        ox, oy, oz = [float(v) * scale for v in sub["offset_kpc"]]
        ax, ay, az = [float(a) for a in sub["axis_ratios"]]
        rs = float(sub["scale_radius_kpc"]) * scale
        w = float(sub["weight"])
        sgn = float(sub.get("spin_sign", 1.0))

        dx = (X - ox) / max(ax, 1e-3)
        dy = (Y - oy) / max(ay, 1e-3)
        dz = (Z - oz) / max(az, 1e-3)
        r_ell = np.sqrt(dx**2 + dy**2 + dz**2)

        amp = w / ((1.0 + (r_ell / max(rs, 1e-3)) ** 2) ** 1.25)
        phi = np.arctan2(dy, dx)
        phase = sgn * 0.35 * phi + float(phase_t)
        psi += amp * np.exp(1j * phase)

    psi = psi * mask
    m_amp = float(np.max(np.abs(psi)))
    if m_amp > 0:
        psi = psi / m_amp
    return psi.astype(np.complex128)


def init_milky_way_disk_field(grid, R0_kpc=15.0, m_arms=2, data_file="milky_way.json", phase_t=0.0):
    """Строит 3D-поле диска Млечного Пути из файла данных (балдж + экспоненциальный диск + рукава)."""
    X, Y, Z, mask = grid["X"], grid["Y"], grid["Z"], grid["mask"]
    cfg_path = DATA_DIR / data_file
    with open(cfg_path, "r", encoding="utf-8") as f:
        cfg = json.load(f)

    ref_r = float(cfg.get("disk_radius_kpc", 15.0))
    scale = float(R0_kpc) / max(ref_r, 1e-6)

    Rd = float(cfg.get("scale_length_Rd_kpc", 3.2)) * scale
    hz = float(cfg.get("scale_height_hz_kpc", 0.35)) * scale
    Rb = float(cfg.get("bulge_radius_kpc", 1.1)) * scale
    f_bulge = float(cfg.get("bulge_fraction", 0.25))
    arms = int(m_arms) if m_arms is not None else int(cfg.get("spiral_arms", 2))
    eps_sp = float(cfg.get("spiral_contrast", 0.22))
    pitch_rad = np.deg2rad(float(cfg.get("pitch_angle_deg", 12.5)))

    rho = np.sqrt(X**2 + Y**2)
    r_sph = np.sqrt(rho**2 + Z**2)
    phi = np.arctan2(Y, X)

    amp_bulge = f_bulge / ((1.0 + (r_sph / max(Rb, 1e-3)) ** 2) ** 1.5)

    z_arg = np.clip(np.abs(Z) / max(hz, 1e-3), 0.0, 20.0)
    sech2 = 1.0 / (np.cosh(z_arg) ** 2)
    amp_disk = np.exp(-rho / max(Rd, 1e-3)) * sech2

    k_cot = 1.0 / max(np.tan(pitch_rad), 1e-3)
    spiral_mod = 1.0 + eps_sp * np.cos(float(arms) * phi - k_cot * np.log(1.0 + rho / max(Rd, 1e-3)))

    amp = (amp_bulge + amp_disk * np.maximum(spiral_mod, 0.1)) * mask
    phase = 0.5 * phi + float(phase_t)
    psi = amp * np.exp(1j * phase)

    m_amp = float(np.max(np.abs(psi)))
    if m_amp > 0:
        psi = psi / m_amp
    return psi.astype(np.complex128)
