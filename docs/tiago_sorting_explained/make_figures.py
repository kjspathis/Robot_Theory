"""
Figures for docs/tiago_sorting_explained/tiago_sorting_explained.tex.

Stage 1 (run):     runs demo 04 UNCHANGED (1_mujoco/04_tiago_fruit_sorting.py, main()), with two
                   hooks: a recorder that logs physics signals at 500 Hz (finger positions,
                   actuator forces, pad-fruit contact forces, fruit pose in the gripper frame)
                   and the full state at 50 Hz, and a camera that keeps every detection.
                   -> outputs/mujoco/tiago/explain_run.npz + explain_run.json
Stage 2 (figures): restores logged states, renders them, and plots the logged signals.
                   -> docs/tiago_sorting_explained/fig/*.png + numbers.json

Run:  source setup/env.sh && python docs/tiago_sorting_explained/make_figures.py [--skip-run]
"""
import argparse
import importlib
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.normpath(os.path.join(HERE, "..", ".."))
sys.path.insert(0, os.path.join(ROOT, "1_mujoco"))
import mujoco  # noqa: E402

M = importlib.import_module("04_tiago_fruit_sorting")
S = M.S
OUT = os.path.join(ROOT, "outputs", "mujoco", "tiago")
FIG = os.path.join(HERE, "fig")
RUN_NPZ, RUN_JSON = os.path.join(OUT, "explain_run.npz"), os.path.join(OUT, "explain_run.json")
FRUIT_NAMES = [f[0] for f in S.FRUITS]


# ============================================================================== stage 1: run
class LogRecorder:
    """Drop-in replacement for demo 04's Recorder: logs instead of filming."""
    instance = None

    def __init__(self, model, speed=2.0, fps=30, enabled=True):
        LogRecorder.instance = self
        self.m, self.status, self.k = model, "", 0
        self.pads = {model.geom("left_pad").id: 0, model.geom("right_pad").id: 1}
        self.fruit_of_geom = {g: FRUIT_NAMES.index(model.body(model.geom_bodyid[g]).name) for g in range(model.ngeom)
                              if model.body(model.geom_bodyid[g]).name in FRUIT_NAMES}
        self.fruit_body = [model.body(n).id for n in FRUIT_NAMES]
        self.fruit_centre = [model.body_geomadr[b] for b in self.fruit_body]   # first geom = main shape, centred
        self.tcp = model.site("tcp").id
        self.act = [model.actuator(a).id for a in ("gripper_left_finger_position", "gripper_right_finger_position")]
        self.fj = [model.joint(j).qposadr[0] for j in ("gripper_left_finger_joint", "gripper_right_finger_joint")]
        self.fast, self.slow, self.statuses = [], [], []
        self.f6 = np.zeros(6)

    def tick(self, d):
        self.k += 1
        if not self.statuses or self.statuses[-1][1] != self.status:
            self.statuses.append((d.time, self.status))
        pad_force, held = [0.0, 0.0], -1
        for i in range(d.ncon):
            c = d.contact[i]
            for pad, other in ((c.geom1, c.geom2), (c.geom2, c.geom1)):
                if pad in self.pads and other in self.fruit_of_geom:
                    mujoco.mj_contactForce(self.m, d, i, self.f6)
                    pad_force[self.pads[pad]] += self.f6[0]
                    held = self.fruit_of_geom[other]
        p_tcp, R_tcp = d.site_xpos[self.tcp], d.site_xmat[self.tcp].reshape(3, 3)
        rel, relc, Rrel = np.full(3, np.nan), np.full(3, np.nan), np.full(9, np.nan)
        if held >= 0:
            rel = R_tcp.T @ (d.xpos[self.fruit_body[held]] - p_tcp)
            relc = R_tcp.T @ (d.geom_xpos[self.fruit_centre[held]] - p_tcp)            # fruit centre in TCP frame
            Rrel = (R_tcp.T @ d.xmat[self.fruit_body[held]].reshape(3, 3)).flatten()  # fruit orientation in TCP frame
        self.fast.append([d.time, *d.qpos[self.fj], *d.ctrl[self.act], *d.actuator_force[self.act],
                          *pad_force, held, *rel, *p_tcp, *relc, *Rrel])
        if self.k % 10 == 0:
            self.slow.append(np.r_[d.time, d.qpos, d.ctrl])

    def save(self, path):
        pass


class LogCamera(M.HeadCamera):
    calls = []

    def detect(self, data):
        found, rgb = super().detect(data)
        truth = {n: data.xpos[self.m.body(n).id].tolist() for n in FRUIT_NAMES}
        clean = {n: {k: (v.tolist() if isinstance(v, np.ndarray) else
                         (float(v) if isinstance(v, (np.floating, float)) else
                          (bool(v) if isinstance(v, (bool, np.bool_)) else
                           ([int(x) for x in v] if k == "bbox" else v))))
                     for k, v in det.items()} for n, det in found.items()}
        LogCamera.calls.append(dict(t=float(data.time), found=clean, truth=truth))
        return found, rgb


def run():
    M.Recorder, M.HeadCamera = LogRecorder, LogCamera
    sys.argv = ["04_tiago_fruit_sorting.py", "--no-video"]
    M.main()
    rec = LogRecorder.instance
    os.makedirs(OUT, exist_ok=True)
    np.savez_compressed(RUN_NPZ, fast=np.array(rec.fast), slow=np.array(rec.slow))
    with open(RUN_JSON, "w") as f:
        json.dump(dict(statuses=rec.statuses, detections=LogCamera.calls), f, indent=1)
    print("saved", RUN_NPZ, RUN_JSON)


# ============================================================================== stage 2: figures
F_T, F_QL, F_QR, F_CL, F_CR, F_AL, F_AR, F_PL, F_PR, F_HELD = range(10)
F_REL, F_TCP, F_RELC, F_RREL = slice(10, 13), slice(13, 16), slice(16, 19), slice(19, 28)


class Scene:
    def __init__(self):
        self.m = S.build(render_size=(1600, 1200))
        self.d = mujoco.MjData(self.m)
        z = np.load(RUN_NPZ)
        self.fast, self.slow = z["fast"], z["slow"]
        js = json.load(open(RUN_JSON))
        self.statuses, self.dets = js["statuses"], js["detections"]
        self.nq, self.nu = self.m.nq, self.m.nu

    def at(self, t):
        k = int(np.argmin(np.abs(self.slow[:, 0] - t)))
        row = self.slow[k]
        self.d.qpos[:] = row[1:1 + self.nq]
        self.d.ctrl[:] = row[1 + self.nq:1 + self.nq + self.nu]
        mujoco.mj_forward(self.m, self.d)
        return self.d

    def status_time(self, prefix, after=0.0):
        for t, s in self.statuses:
            if t >= after and s.startswith(prefix):
                return t
        raise KeyError(prefix)

    def finger_cmd_changes(self):
        c = self.fast[:, F_CL]
        idx = np.nonzero(np.abs(np.diff(c)) > 1e-6)[0] + 1
        return [(self.fast[i, F_T], c[i]) for i in idx]


def font(size):
    """PIL's default font has no Greek: use matplotlib's DejaVu Sans."""
    import matplotlib
    from PIL import ImageFont
    return ImageFont.truetype(os.path.join(matplotlib.get_data_path(), "fonts", "ttf", "DejaVuSans.ttf"), size)


def side_azimuth(d, sc, fruit_y):
    """Azimuth of a view perpendicular to the finger-closing axis (both fingers visible), away from the boxes."""
    c = d.site_xmat[sc.m.site("tcp").id].reshape(3, 3)[:, 1]
    best = None
    for sgn in (1, -1):
        fx, fy = sgn * -c[1], sgn * c[0]                         # horizontal view direction, perpendicular to c
        score = (-fx) if abs(fruit_y) < 0.2 else (fy * np.sign(fruit_y))
        if best is None or score > best[0]:
            best = (score, np.degrees(np.arctan2(fy, fx)))
    return best[1]


def free_cam(lookat, distance, azimuth, elevation):
    cam = mujoco.MjvCamera()
    cam.type = mujoco.mjtCamera.mjCAMERA_FREE
    cam.lookat[:], cam.distance, cam.azimuth, cam.elevation = lookat, distance, azimuth, elevation
    return cam


def render(sc, cam, size=(800, 600), seg=False):
    r = mujoco.Renderer(sc.m, size[1], size[0])
    if seg:
        r.enable_segmentation_rendering()
    r.update_scene(sc.d, camera=cam)
    img = r.render()
    r.close()
    return img


def pick_cycles(sc):
    """For each fruit: times of the key events of its pick-and-place cycle."""
    cmd = sc.finger_cmd_changes()
    cycles = {}
    for t, s in sc.statuses:
        if s.startswith("going to "):
            name = s.split()[-1]
            t_close = next(tc for tc, v in cmd if tc > t and v == M.FINGER_CLOSED)
            t_release = next(tc for tc, v in cmd if tc > t_close and v == M.FINGER_OPEN)
            t_open = sc.status_time("grasping " + name, t)          # then: open, move to the pre-grasp
            grasp_msg = next(s2 for t2, s2 in sc.statuses if t2 > t and s2.startswith("grasping " + name))
            tilt = int(grasp_msg.split("tilted ")[1].split()[0])
            cycles[name] = dict(going=t, open=t_open,
                                pregrasp=t_close - 1.0, grasp=t_close, closed=t_close + 0.8, lifted=t_close + 1.8,
                                carry=sc.status_time("carrying " + name, t), drop=sc.status_time("dropping " + name, t),
                                release=t_release, released=t_release + 0.8, tilt=tilt)
    return cycles


def fig_perception(sc, plt):
    """Head camera at the start: RGB, depth, segmentation; and the point cloud of every fruit."""
    t0 = sc.dets[0]["t"]
    d = sc.at(t0)
    cam = M.HeadCamera(sc.m, FRUIT_NAMES)
    rgb, depth, seg = cam.capture(d)
    geom_ids = np.where(seg[..., 1] == mujoco.mjtObj.mjOBJ_GEOM, seg[..., 0], -1)
    fruit_px = np.full(geom_ids.shape, -1)
    for g, n in cam.fruit_of_geom.items():
        fruit_px[geom_ids == g] = FRUIT_NAMES.index(n)
    palette = plt.get_cmap("tab10")

    fig, ax = plt.subplots(1, 3, figsize=(10, 2.75))
    ax[0].imshow(rgb); ax[0].set_title("RGB: τι «βλέπει» η κάμερα", fontsize=10)
    im = ax[1].imshow(np.where(depth > 5, np.nan, depth), cmap="viridis")
    ax[1].set_title("Βάθος (m) ανά pixel", fontsize=10)
    cb = fig.colorbar(im, ax=ax[1], fraction=0.035, pad=0.02); cb.ax.tick_params(labelsize=7)
    segimg = np.full(rgb.shape, 0.82)
    segimg[geom_ids >= 0] = 0.6
    for i in range(len(FRUIT_NAMES)):
        segimg[fruit_px == i] = palette(i)[:3]
    ax[2].imshow(segimg); ax[2].set_title("Segmentation: ποιο φρούτο είναι κάθε pixel", fontsize=10)
    for i, n in enumerate(FRUIT_NAMES):
        vs, us = np.nonzero(fruit_px == i)
        if len(us):
            ax[2].text(us.mean(), vs.min() - 6, n, fontsize=6.5, ha="center", va="bottom", color="k")
    for a in ax:
        a.set_xticks([]); a.set_yticks([])
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "perception_rgb_depth_seg.png"), dpi=220, bbox_inches="tight", pad_inches=0.03)
    plt.close(fig)

    # ---- point clouds: top view of every fruit + side view of one -----------------------------
    det0 = sc.dets[0]
    fig, ax = plt.subplots(1, 2, figsize=(7.6, 3.7), gridspec_kw=dict(width_ratios=[1.25, 1]))
    a = ax[0]
    tf, td, tw = S.TABLE_FRONT, S.TABLE_DEPTH, S.TABLE_WIDTH
    a.plot([tw / 2, -tw / 2, -tw / 2, tw / 2, tw / 2], [tf, tf, tf + td, tf + td, tf], color="0.4", lw=1.2)
    for bname, (bx, by, _) in S.BOXES.items():
        s = S.BOX_SIZE / 2
        a.add_patch(plt.Rectangle((-by - s, bx - s), 2 * s, 2 * s, fill=False, ls="--", color="0.3"))
        a.text(-by, bx, bname.replace("_", " ") + "\n(γνωστή θέση)", ha="center", va="center", fontsize=6, color="0.3")
    sides = {}
    for i, n in enumerate(FRUIT_NAMES):
        ids = [g for g, nn in cam.fruit_of_geom.items() if nn == n]
        vs, us = np.nonzero(np.isin(geom_ids, ids))
        if len(us) < 40:
            continue
        pts = cam.pixels_to_world(d, us, vs, depth)
        top = np.percentile(pts[:, 2], 95)
        cap = pts[:, 2] > top - 0.008
        sides[n] = (pts, cap, top)
        col = palette(i)
        a.scatter(-pts[::3, 1], pts[::3, 0], s=1, color=col, alpha=0.25)
        a.scatter(-pts[cap, 1], pts[cap, 0], s=1.5, color=col, alpha=0.9)
        est, tru = np.array(det0["found"][n]["xy"]), np.array(det0["truth"][n][:2])
        a.plot(-tru[1], tru[0], "o", mfc="none", mec="k", ms=6, mew=1.0)
        a.plot(-est[1], est[0], "+", color="k", ms=6, mew=1.3)
        if det0["found"][n]["elongated"]:
            ax_ = np.array(det0["found"][n]["long_axis"]) * 0.06
            a.annotate("", xy=(-(est[1] + ax_[1]), est[0] + ax_[0]), xytext=(-(est[1] - ax_[1]), est[0] - ax_[0]),
                       arrowprops=dict(arrowstyle="<->", color="k", lw=1.3))
        dx, dy, ha, va = {"avocado_2": (0.02, -0.045, "left", "top"), "peach_1": (-0.02, -0.045, "right", "top"),
                          "avocado_1": (0.0, 0.045, "center", "bottom"), "apple_1": (0.0, 0.045, "center", "bottom")
                          }.get(n, (0.0, -0.045, "center", "top"))
        a.text(-est[1] + dx, est[0] + dy, n, ha=ha, va=va, fontsize=6)
    bx0, by0 = M.PERCEIVE_POSE
    a.plot(-by0, bx0, "s", color="0.2", ms=7)
    a.text(-by0 + 0.04, bx0 + 0.03, "TIAGo (βάση)", ha="left", va="bottom", fontsize=7)
    a.annotate("", xy=(-by0, bx0 + 0.25), xytext=(-by0, bx0), arrowprops=dict(arrowstyle="->", lw=1.5, color="tab:red"))
    a.annotate("", xy=(-by0 - 0.25, bx0), xytext=(-by0, bx0), arrowprops=dict(arrowstyle="->", lw=1.5, color="tab:green"))
    a.text(-by0 + 0.02, bx0 + 0.22, "$x_W$", color="tab:red", fontsize=9)
    a.text(-by0 - 0.29, bx0 + 0.02, "$y_W$", color="tab:green", fontsize=9)
    a.set_aspect("equal"); a.set_xlim(-0.72, 0.72); a.set_ylim(-0.08, 1.42)
    xt = np.arange(-0.6, 0.61, 0.2)
    a.set_xticks(xt); a.set_xticklabels([f"{-v:+.1f}" for v in xt])
    a.set_xlabel("$y_W$ (m): αριστερά = θετικό"); a.set_ylabel("$x_W$ (m)")
    a.set_title("Κάτοψη στο world frame\n+ εκτίμηση κέντρου, ○ αληθινό κέντρο", fontsize=8.5)
    # side view of one fruit: why the "cap"
    n = "apple_1" if "apple_1" in sides else next(iter(sides))
    pts, cap, top = sides[n]
    b = ax[1]
    b.scatter(pts[~cap, 0] * 100, (pts[~cap, 2] - S.TABLE_HEIGHT) * 100, s=1, color="0.6", label="ορατά σημεία")
    b.scatter(pts[cap, 0] * 100, (pts[cap, 2] - S.TABLE_HEIGHT) * 100, s=1.5, color="tab:red", label="«καπάκι»")
    tru = np.array(det0["truth"][n])
    th = np.linspace(0, 2 * np.pi, 200)
    b.plot((tru[0] + 0.037 * np.cos(th)) * 100, (0.035 + 0.035 * np.sin(th)) * 100, "k--", lw=1, label="πραγματικό σχήμα")
    est = np.array(det0["found"][n]["xy"])
    b.axvline(est[0] * 100, color="tab:red", lw=1); b.axvline(tru[0] * 100, color="k", lw=1, ls=":")
    b.annotate("από την κάμερα", xy=(tru[0] * 100 - 2.9, 5.6), xytext=(tru[0] * 100 - 4.4, 8.6), fontsize=7,
               arrowprops=dict(arrowstyle="->"))
    b.text(est[0] * 100 - 0.1, 9.25, "εκτίμηση", color="tab:red", fontsize=6.5, ha="right")
    b.text(tru[0] * 100 + 0.1, 9.25, "αληθινό", color="k", fontsize=6.5, ha="left")
    b.set_xlim(tru[0] * 100 - 4.6, tru[0] * 100 + 4.6)
    b.set_aspect("equal"); b.set_xlabel("$x_W$ (cm)"); b.set_ylabel("ύψος πάνω από το τραπέζι (cm)")
    b.set_title(f"Πλάγια όψη ({n}): η κάμερα\nβλέπει μόνο το μπροστινό μισό", fontsize=8.5)
    b.legend(fontsize=6, loc="lower right", markerscale=3)
    b.set_ylim(-1.2, 9.8)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "perception_point_cloud.png"), dpi=220, bbox_inches="tight", pad_inches=0.03)
    plt.close(fig)


def fig_keyframes(sc, cycles, name, fname):
    from PIL import Image, ImageDraw
    c = cycles[name]
    steps = [("1. pre-grasp (12 cm πίσω)", c["pregrasp"]), ("2. στο grasp pose, ανοιχτό", c["grasp"] - 0.02),
             ("3. κλείσιμο δαχτύλων", c["closed"]), ("4. ανύψωση 15 cm", c["lifted"]),
             ("5. πάνω από το κουτί", c["release"] - 0.02), ("6. άνοιγμα: πέφτει", c["released"] + 0.4)]
    fnt = font(26)
    tiles = []
    d = sc.at(c["closed"])
    az = side_azimuth(d, sc, d.xpos[sc.m.body(name).id][1])
    for label, t in steps:
        d = sc.at(t)
        tcp = d.site_xpos[sc.m.site("tcp").id].copy()
        img = render(sc, free_cam(tcp - [0, 0, 0.03], 0.60, az, -40), size=(640, 480))
        im = Image.fromarray(img)
        dr = ImageDraw.Draw(im)
        dr.text((14, 10), label, fill=(255, 255, 255), font=fnt, stroke_width=3, stroke_fill=(0, 0, 0))
        dr.text((14, 444), f"t = {t:.1f} s", fill=(255, 255, 255), font=font(20),
                stroke_width=2, stroke_fill=(0, 0, 0))
        tiles.append(im)
    W, H = tiles[0].size
    sheet = Image.new("RGB", (3 * W + 2 * 8, 2 * H + 8), "white")
    for k, im in enumerate(tiles):
        sheet.paste(im, ((k % 3) * (W + 8), (k // 3) * (H + 8)))
    sheet.save(os.path.join(FIG, fname))


def fig_grasps(sc, cycles):
    from PIL import Image, ImageDraw
    fnt = font(24)
    picks = [n for n in ("apple_2", "peach_2", "avocado_2", "pepper_1") if n in cycles]
    tiles = []
    for n in picks:
        c = cycles[n]
        d = sc.at(c["closed"])
        tcp = d.site_xpos[sc.m.site("tcp").id].copy()
        az = side_azimuth(d, sc, d.xpos[sc.m.body(n).id][1])
        img = render(sc, free_cam(tcp - [0, 0, 0.01], 0.40, az, -22), size=(560, 460))
        im = Image.fromarray(img)
        ImageDraw.Draw(im).text((12, 10), f"{n}: κλίση {c['tilt']}°", fill=(255, 255, 255), font=fnt,
                                stroke_width=3, stroke_fill=(0, 0, 0))
        tiles.append(im)
    W, H = tiles[0].size
    sheet = Image.new("RGB", (len(tiles) * W + (len(tiles) - 1) * 8, H), "white")
    for k, im in enumerate(tiles):
        sheet.paste(im, (k * (W + 8), 0))
    sheet.save(os.path.join(FIG, "grasp_closeups.png"))


def fig_scene_views(sc):
    """Overview at the start and the photo vs the simulated head camera."""
    from PIL import Image
    d = sc.at(sc.dets[0]["t"])
    Image.fromarray(render(sc, "overview", size=(1200, 840))).save(os.path.join(FIG, "overview_start.png"))
    src = os.path.join(OUT, "04_photo_vs_head_camera.png")
    if os.path.exists(src):
        im = Image.open(src)
        im.thumbnail((1800, 1800))
        im.save(os.path.join(FIG, "photo_vs_head_camera.png"))
    src = os.path.join(OUT, "04_detections.png")
    if os.path.exists(src):
        Image.open(src).save(os.path.join(FIG, "detections.png"))
    # the drop: wide view over the box at release
    return d


def fig_force(sc, cycles, name, plt, numbers):
    c = cycles[name]
    f = sc.fast
    t0, t1 = c["open"] - 0.3, c["released"] + 0.6
    w = (f[:, F_T] >= t0) & (f[:, F_T] <= t1)
    t = f[w, F_T]
    kind = next(k for n, k, *_ in S.FRUITS if n == name)
    m = S.FRUIT_MASS[kind]
    mu = max(1.5, 1.2)                                    # MuJoCo uses the larger friction of the pair
    fmin = m * 9.81 / (2 * mu)
    fig, ax = plt.subplots(3, 1, figsize=(6.3, 4.9), sharex=True, gridspec_kw=dict(height_ratios=[1, 1.35, 1]))
    open_cm = (f[w, F_QL] + f[w, F_QR]) * 100
    cmd_cm = (f[w, F_CL] + f[w, F_CR]) * 100
    ax[0].plot(t, cmd_cm, color="0.5", ls="--", label="εντολή (ctrl): ανοιχτό 9 cm / κλειστό 0")
    ax[0].plot(t, open_cm, color="tab:blue", lw=2, label="πραγματικό άνοιγμα δαχτύλων")
    ax[0].set_ylabel("άνοιγμα (cm)"); ax[0].legend(fontsize=6.5, loc="center right"); ax[0].set_ylim(-0.5, 10)
    ax[1].plot(t, -f[w, F_AL], color="tab:orange", lw=2, label="δύναμη actuator, αριστερό δάχτυλο")
    ax[1].plot(t, f[w, F_PL], color="tab:green", lw=1.2, alpha=0.9, label="κάθετη δύναμη επαφής pad–φρούτο")
    ax[1].axhline(5.197, color="tab:red", ls="--", lw=1.2)
    ax[1].text(t0 + 0.05, 5.45, "όριο actuator: 5.2 N", color="tab:red", fontsize=6.5)
    ax[1].axhline(fmin, color="k", ls=":", lw=1.2)
    ax[1].text(t0 + 0.05, fmin + 0.2, f"ελάχιστη: mg/(2μ) = {fmin:.2f} N", fontsize=6.5)
    ax[1].set_ylabel("δύναμη (N)"); ax[1].set_ylim(-0.3, 8.2); ax[1].legend(fontsize=6.5, loc="upper right")
    held = (f[w, F_HELD] == FRUIT_NAMES.index(name)) & (t < c["release"])
    relc = f[w, F_RELC] * 1000
    Rr = f[w, F_RREL].reshape(-1, 3, 3)
    ref_k = np.nonzero((t > c["lifted"]) & held)[0]
    k0 = np.nonzero((t > c["closed"]) & held)[0][0]             # reference: fingers just closed
    dev = np.linalg.norm(relc - relc[k0], axis=1)
    ang, axis_y = np.full(len(t), np.nan), np.full(len(t), np.nan)
    for k in np.nonzero(held)[0]:
        dR = Rr[k] @ Rr[k0].T                                     # rotation since closing, in the TCP frame
        ang[k] = np.degrees(np.arccos(np.clip((np.trace(dR) - 1) / 2, -1, 1)))
        wv = np.array([dR[2, 1] - dR[1, 2], dR[0, 2] - dR[2, 0], dR[1, 0] - dR[0, 1]])
        if np.linalg.norm(wv) > 1e-9:
            axis_y[k] = abs(wv[1]) / np.linalg.norm(wv)           # 1 = about the finger closing axis
    dd = relc - relc[k0]
    along_close = np.abs(dd[:, 1])                                # fingers + fruit drifting sideways together
    along_pads = np.hypot(dd[:, 0], dd[:, 2])                     # fruit sliding over the pad surface
    ax[2].plot(t[held], along_close[held], color="tab:brown", lw=1.8, label="πλάγια: δάχτυλα + φρούτο μαζί (άξονας κλεισίματος)")
    ax[2].plot(t[held], along_pads[held], color="tab:purple", lw=1.8, label="ολίσθηση πάνω στα pads")
    ax[2].plot(t[held], ang[held], color="0.4", lw=1.0, ls=":", label="στροφή (°): σχεδόν μηδέν")
    ax[2].set_ylabel("μετατόπιση\nστον gripper (mm)"); ax[2].set_xlabel("χρόνος προσομοίωσης (s)")
    ax[2].legend(fontsize=6, loc="upper left")
    top = np.nanmax(np.r_[along_close[held], along_pads[held]])
    ax[2].set_ylim(0, max(2.0, top * 1.3))
    for a in ax:
        for key, lab in (("grasp", "κλείνει"), ("lifted", "σηκωμένο"), ("carry", "οδήγηση"), ("release", "ανοίγει")):
            a.axvline(c[key], color="0.75", lw=0.8)
        a.grid(alpha=0.25)
    for key, lab in (("grasp", "κλείνει"), ("lifted", "σηκωμένο"), ("carry", "οδηγεί στο κουτί"), ("release", "ανοίγει")):
        ax[0].text(c[key] + 0.05, 9.4, lab, fontsize=6.5, color="0.35", va="top")
    fig.suptitle(f"{name} (m = {m:.2f} kg): από το κλείσιμο ως την απελευθέρωση", fontsize=9)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "grip_force.png"), dpi=220, bbox_inches="tight", pad_inches=0.03)
    plt.close(fig)
    hold = (t > c["lifted"]) & (t < c["release"]) & held
    k1 = np.nonzero(hold)[0][-1]
    numbers["slip"] = dict(rot_deg_at_release=float(ang[k1]), centre_mm_at_release=float(dev[k1]),
                           frac_about_closing_axis=float(np.nanmedian(axis_y[hold][-200:])),
                           lever_x_mm=float(relc[k0][0]), lever_y_mm=float(relc[k0][1]), lever_z_mm=float(relc[k0][2]),
                           rot_deg_at_carry=float(ang[np.argmin(np.abs(t - c["carry"]))]),
                           rot_deg_at_drop=float(ang[np.argmin(np.abs(t - c["drop"]))]))
    numbers["force"] = dict(fruit=name, mass=m, mu=mu, fmin=fmin,
                            act_hold_mean=float(np.mean(-f[w, F_AL][hold])),
                            contact_hold_mean=float(np.mean(f[w, F_PL][hold])),
                            contact_hold_max=float(np.max(f[w, F_PL][hold])),
                            open_when_closed_cm=float(np.median(open_cm[hold])))


def fig_motion(sc, cycles, name, plt, numbers):
    c = cycles[name]
    s = sc.slow
    t0, t1 = c["going"] - 0.2, c["released"] + 2.5
    w = (s[:, 0] >= t0) & (s[:, 0] <= t1)
    t = s[w, 0]
    ctrl = s[w, 1 + sc.nq:1 + sc.nq + sc.nu]
    qpos = s[w, 1:1 + sc.nq]
    acts = [sc.m.actuator(a).id for a in M.ARM_ACTS]
    jadr = [sc.m.joint(j).qposadr[0] for j in M.ARM_JOINTS]
    fig, ax = plt.subplots(2, 1, figsize=(6.4, 4.7), sharex=True, gridspec_kw=dict(height_ratios=[1.4, 1]))
    cmap = plt.get_cmap("tab10")
    for k, (a, j) in enumerate(zip(acts, jadr)):
        lab = "torso (m)" if k == 0 else f"arm_{k}"
        ax[0].plot(t, ctrl[:, a], color=cmap(k), lw=1.8, label=lab)
        ax[0].plot(t, qpos[:, j], color=cmap(k), lw=0.8, ls=":")
    ax[0].set_ylabel("αρθρώσεις (rad)\n— εντολή, ··· πραγματική"); ax[0].legend(ncol=4, fontsize=6.5, loc="lower center",
                                                                              bbox_to_anchor=(0.5, 1.0))
    b_ad = [sc.m.joint(j).qposadr[0] for j in ("base_x", "base_y")]
    tcp = np.array([sc.fast[np.argmin(np.abs(sc.fast[:, F_T] - tt)), F_TCP] for tt in t])
    ax[1].plot(t, tcp[:, 2] - S.TABLE_HEIGHT, color="k", lw=1.8, label="ύψος TCP πάνω από το τραπέζι (m)")
    ax[1].plot(t, qpos[:, b_ad[1]], color="tab:green", lw=1.5, label="θέση βάσης y (m)")
    ax[1].set_ylabel("m"); ax[1].set_xlabel("χρόνος προσομοίωσης (s)"); ax[1].legend(fontsize=6.5, loc="upper left")
    phases = [("going", "οδήγηση + κοιτάζει"), ("open", "→pre-grasp"), ("pregrasp", "ευθεία"),
              ("grasp", "κλείνει"), ("closed", "ανύψωση"), ("lifted", "→carry"), ("carry", "οδήγηση"),
              ("drop", "→πάνω από κουτί"), ("release", "ανοίγει")]
    for a in ax:
        for key, _ in phases:
            a.axvline(c[key], color="0.8", lw=0.8)
        a.grid(alpha=0.2)
    ylim = ax[1].get_ylim()
    for key, lab in phases:
        ax[1].text(c[key] + 0.08, ylim[0] + 0.02 * (ylim[1] - ylim[0]), lab, fontsize=6, rotation=90, va="bottom", color="0.3")
    fig.suptitle(f"Ένας κύκλος ({name}): ό,τι στέλνει ο κώδικας στους servos", fontsize=9, y=0.995)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "motion_timeline.png"), dpi=220, bbox_inches="tight", pad_inches=0.03)
    plt.close(fig)
    numbers["motion"] = {k: (round(v, 2) if isinstance(v, float) else v) for k, v in c.items()}


def fig_drop(sc, cycles, name):
    from PIL import Image, ImageDraw
    c = cycles[name]
    d = sc.at(c["release"] - 0.02)
    tcp = d.site_xpos[sc.m.site("tcp").id].copy()
    a = Image.fromarray(render(sc, free_cam(tcp - [0, 0, 0.12], 1.05, 200, -22), size=(700, 520)))
    d = sc.at(c["released"] + 0.6)
    b = Image.fromarray(render(sc, free_cam(tcp - [0, 0, 0.12], 1.05, 200, -22), size=(700, 520)))
    fnt = font(24)
    for im, lab in ((a, "λίγο πριν ανοίξει"), (b, "0.6 s μετά: μέσα στο κουτί")):
        ImageDraw.Draw(im).text((12, 10), lab, fill=(255, 255, 255), font=fnt, stroke_width=3, stroke_fill=(0, 0, 0))
    sheet = Image.new("RGB", (2 * 700 + 8, 520), "white")
    sheet.paste(a, (0, 0)); sheet.paste(b, (708, 0))
    sheet.save(os.path.join(FIG, "drop.png"))


def fig_close_views(sc, numbers):
    """What the head camera sees at the 'measure again from close by' step, for three fruit."""
    from PIL import Image, ImageDraw
    first = sc.dets[0]
    order = sorted(first["found"], key=lambda n: first["found"][n]["xy"][0])
    found = {n: (n in sc.dets[1 + k]["found"]) for k, n in enumerate(order) if 1 + k < len(sc.dets)}
    numbers["close_found"] = found
    fnt = font(22)
    tiles = []
    for n in ("avocado_2", "peach_1", "pepper_1"):
        k = order.index(n)
        sc.at(sc.dets[1 + k]["t"] - 0.02)
        im = Image.fromarray(render(sc, "head_camera", size=(560, 390)))
        ImageDraw.Draw(im).text((12, 10), f"στόχος: {n} · βρέθηκε: {'ναι' if found[n] else 'όχι'}",
                                fill=(255, 255, 255), font=fnt, stroke_width=3, stroke_fill=(0, 0, 0))
        tiles.append(im)
    sheet = Image.new("RGB", (3 * 560 + 16, 390), "white")
    for k, im in enumerate(tiles):
        sheet.paste(im, (k * 568, 0))
    sheet.save(os.path.join(FIG, "close_views.png"))


def carry_numbers(sc, cycles, numbers):
    """The carry pose: where the TCP was planned to be (FK of the command) and where it really is."""
    c = cycles["apple_2"]
    t = c["drop"] - 0.05                                         # base stopped, arm in carry pose
    d = sc.at(t)
    ik = M.ArmIK(sc.m)
    acts = [sc.m.actuator(a).id for a in M.ARM_ACTS]
    base = [d.qpos[sc.m.joint(j).qposadr[0]] for j in ("base_x", "base_y", "base_yaw")]
    p_cmd, _ = ik.fk(d.ctrl[acts], base)
    p_real = d.site_xpos[sc.m.site("tcp").id].copy()
    j3 = sc.m.joint("arm_3_joint").qposadr[0]
    contacts = sorted({tuple(sorted((sc.m.body(sc.m.geom_bodyid[cc.geom1]).name, sc.m.body(sc.m.geom_bodyid[cc.geom2]).name)))
                       for cc in d.contact[:d.ncon]})
    numbers["carry"] = dict(t=t, tcp_cmd=p_cmd.tolist(), tcp_real=p_real.tolist(),
                            arm3_cmd=float(d.ctrl[sc.m.actuator("arm_position_3_position").id]), arm3_real=float(d.qpos[j3]),
                            contacts=[list(x) for x in contacts if not any(n in x for n in FRUIT_NAMES)])


def drift_numbers(sc, cycles, numbers):
    f, t = sc.fast, sc.fast[:, F_T]
    rows = []
    for n, c in cycles.items():
        held = f[:, F_HELD] == FRUIT_NAMES.index(n)
        k0 = np.nonzero(held & (t > c["closed"]))[0][0]
        k1 = np.nonzero(held & (t < c["release"]))[0][-1]
        dd = (f[k1, F_RELC] - f[k0, F_RELC]) * 1000
        rows.append(dict(name=n, hold_s=round(float(t[k1] - t[k0]), 1), sideways_mm=round(float(abs(dd[1])), 1),
                         over_pads_mm=round(float(np.hypot(dd[0], dd[2])), 1), down_mm=round(float(dd[2]), 1),
                         pad_mean_N=round(float(f[k0:k1, F_PL:F_PR + 1].mean()), 2)))
    numbers["drift"] = rows


def detection_numbers(sc, numbers):
    first = sc.dets[0]
    rows = []
    chosen = sorted(first["found"], key=lambda n: first["found"][n]["xy"][0])
    for k, n in enumerate(chosen):
        det = first["found"][n]
        err0 = float(np.linalg.norm(np.array(det["xy"]) - np.array(first["truth"][n][:2])) * 100)
        close = sc.dets[1 + k] if 1 + k < len(sc.dets) else None
        err1 = None
        if close and n in close["found"]:
            err1 = float(np.linalg.norm(np.array(close["found"][n]["xy"]) - np.array(close["truth"][n][:2])) * 100)
        kind = next(kk for nn, kk, *_ in S.FRUITS if nn == n)
        rows.append(dict(name=n, kind=kind, colour=det["colour"], box=M.BOX_FOR_COLOUR[det["colour"]],
                         rgb=[round(x) for x in det["rgb"]], elong=round(det["elongation"], 2),
                         elongated=det["elongated"], pixels=det["pixels"], err_far_cm=round(err0, 2),
                         err_close_cm=None if err1 is None else round(err1, 2),
                         top_cm=round((det["top"] - S.TABLE_HEIGHT) * 100, 1), mass=S.FRUIT_MASS[kind]))
    numbers["detections"] = rows
    numbers["order"] = chosen


def stage2():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.family": "DejaVu Sans", "axes.titlesize": 9, "font.size": 7.5, "lines.linewidth": 1.2})
    os.makedirs(FIG, exist_ok=True)
    sc = Scene()
    cycles = pick_cycles(sc)
    numbers = dict(cycles={n: {k: (round(v, 2) if isinstance(v, float) else v) for k, v in c.items()}
                           for n, c in cycles.items()},
                   statuses=sc.statuses[:6], sim_time=float(sc.fast[-1, F_T]),
                   focal_px=float(0.5 * M.CAMERA_SIZE[1] / np.tan(np.radians(sc.m.cam_fovy[sc.m.camera("head_camera").id]) / 2)),
                   fovy=float(sc.m.cam_fovy[sc.m.camera("head_camera").id]))
    detection_numbers(sc, numbers)
    fig_scene_views(sc)
    fig_perception(sc, plt)
    fig_keyframes(sc, cycles, "avocado_2", "keyframes_avocado.png")
    fig_grasps(sc, cycles)
    fig_force(sc, cycles, "apple_2", plt, numbers)
    fig_motion(sc, cycles, "apple_2", plt, numbers)
    fig_drop(sc, cycles, "apple_2")
    fig_close_views(sc, numbers)
    carry_numbers(sc, cycles, numbers)
    drift_numbers(sc, cycles, numbers)
    with open(os.path.join(FIG, "numbers.json"), "w") as f:
        json.dump(numbers, f, indent=1, ensure_ascii=False)
    print("figures in", FIG)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--skip-run", action="store_true", help="reuse the logged run")
    args = ap.parse_args()
    if not args.skip_run:
        run()
    stage2()
