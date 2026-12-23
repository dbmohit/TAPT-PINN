"""
PINN Transfer Learning: Fixed Strategies -- ABLATION BUILD
==========================================================
Copy of py_script/adv_tl_fixed.py with the same three design decisions made
switchable as in adv_ablate.py, plus the transfer-alignment controls and the
physics-based boundedness correction. Running this WITHOUT any of the new flags
reproduces adv_tl_fixed.py exactly (same seed -> same initialisation, same path).

Strategies (unchanged, follow the code not the docs -- "unified" lives in the
separate script adv_tl_unified.py and is NOT reachable from here):

Strategy 1: Multi-Model TL         -- load the source .h5 wholesale, per window
Strategy 2: Unfreeze Normalize     -- fresh model with target window bounds, copy Dense
Strategy 3: Full Fine-tuning       -- fresh model, set_weights, chain across windows

New flags
---------
  --no_pcgrad          plain summed gradients instead of the conflict projection
  --n_windows N        number of temporal windows (default 4; 1 = no splitting)
  --transfer_mode M    matched | whole | misaligned
                         matched    : window k of the source -> window k of the target
                                      (the TAPT behaviour; unchanged default)
                         whole      : naive whole-network transfer, only valid with
                                      --n_windows 1 on both source and target
                         misaligned : control -- source window 1 is loaded into EVERY
                                      target window (Normalize bounds still re-fit per
                                      window). Isolates whether temporal alignment,
                                      the core TAPT claim, actually matters.
  --bound_mode MODE    none | soft | hard  (maximum-principle correction)
  --bound_weight W     weight of the soft boundedness penalty (default 1.0)
  --smoke              tiny run for pipeline verification (epochs=40, n_pde=5000, n_iv=500)

Usage:
  python3 rerun_exp/py_script/adv_tl_ablate.py \
      --source_dir ./results/runs/A_PT-TC2_seed42 \
      --source_test 2 --target_test 3 --strategy 2 \
      --epochs 5000 --lr 1e-3 --bound_mode hard --skip_scratch \
      --output_dir ./results/runs/<run_id> --seed 42

Reference: Lauritzen et al. (2012), GMD 5, 887-901
"""

import tensorflow as tf
import numpy as np
from pyDOE import lhs
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import os
import sys
import argparse
import time as time_module
import logging
from datetime import datetime

tf.keras.backend.set_floatx('float64')

# =============================================================================
# GPU configuration (added for A100 cluster runs -- see GPU_EDITS.md)
# TensorFlow places ops on GPU automatically when a CUDA device is visible.
# This block only enables memory growth and logs visibility; it does not
# change any numerics.
# =============================================================================
_gpus = tf.config.list_physical_devices('GPU')
if _gpus:
    try:
        for _g in _gpus:
            tf.config.experimental.set_memory_growth(_g, True)
    except RuntimeError as _e:
        print(f"[GPU] memory growth could not be set: {_e}")
    print(f"[GPU] {len(_gpus)} GPU(s) visible to TensorFlow: {[g.name for g in _gpus]}")
else:
    print("[GPU] WARNING: No GPU visible to TensorFlow -- running on CPU.")

# =============================================================================
# Arguments
# =============================================================================
parser = argparse.ArgumentParser(
    description='PINN Transfer Learning: Fixed Strategies (ablation build)')
parser.add_argument('--source_dir', type=str, required=True,
                    help='Directory containing pretrained models (model1 through modelK)')
parser.add_argument('--source_test', type=int, required=True, choices=[1, 2, 3],
                    help='Source test case used for pretraining')
parser.add_argument('--target_test', type=int, required=True, choices=[1, 2, 3],
                    help='Target test case to fine-tune on')
parser.add_argument('--strategy', type=int, default=1, choices=[1, 2, 3],
                    help='TL Strategy: 1=Multi-Model, 2=Unfreeze Normalize, 3=Full Fine-tune')
parser.add_argument('--epochs', type=int, default=5000,
                    help='Training epochs')
parser.add_argument('--output_dir', type=str, default='./tl_fixed_results',
                    help='Output directory')
parser.add_argument('--n_pde', type=int, default=200000,
                    help='PDE collocation points')
parser.add_argument('--n_iv', type=int, default=20000,
                    help='Initial condition points')
parser.add_argument('--lr', type=float, default=1e-3,
                    help='Learning rate')
parser.add_argument('--seed', type=int, default=42,
                    help='Random seed')
parser.add_argument('--n_units', type=int, default=64,
                    help='Units per hidden layer')
parser.add_argument('--n_layers', type=int, default=6,
                    help='Number of hidden layers')
parser.add_argument('--skip_scratch', action='store_true',
                    help='Skip scratch model comparison')
# ---- ablation flags (new; defaults reproduce adv_tl_fixed.py) ---------------
parser.add_argument('--no_pcgrad', action='store_true',
                    help='Ablation: no conflicting-gradient projection, plain summed gradients')
parser.add_argument('--n_windows', type=int, default=4,
                    help='Number of temporal training windows (1 = no temporal splitting)')
parser.add_argument('--transfer_mode', type=str, default='matched',
                    choices=['matched', 'whole', 'misaligned'],
                    help='Which source checkpoint feeds which target window')
parser.add_argument('--bound_mode', type=str, default='none', choices=['none', 'soft', 'hard'],
                    help='Maximum-principle correction: none | soft penalty | hard sigmoid head')
parser.add_argument('--bound_weight', type=float, default=1.0,
                    help='Weight of the soft boundedness penalty')
parser.add_argument('--smoke', action='store_true',
                    help='Tiny verification run (epochs=40, n_pde=5000, n_iv=500)')

args = parser.parse_args()

# Smoke run: shrink the problem, keep the code path identical
if args.smoke:
    args.epochs = 40
    args.n_pde = 5000
    args.n_iv = 500

# Ablation switches as plain Python constants (baked into the @tf.function at trace time)
USE_PCGRAD = not args.no_pcgrad
N_WINDOWS = args.n_windows
TRANSFER_MODE = args.transfer_mode
BOUND_MODE = args.bound_mode
BOUND_WEIGHT = args.bound_weight

np.random.seed(args.seed)
tf.random.set_seed(args.seed)

os.makedirs(args.output_dir, exist_ok=True)

log_file = os.path.join(args.output_dir,
    f'tl_fixed_s{args.strategy}_tc{args.source_test}to{args.target_test}_{datetime.now().strftime("%Y%m%d_%H%M%S")}.log')
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[logging.FileHandler(log_file), logging.StreamHandler(sys.stdout)]
)
logger = logging.getLogger(__name__)

strategy_names = {
    1: "Multi-Model TL (4 pretrained models)",
    2: "Unfreeze Normalize Layer",
    3: "Full Fine-tuning"
}

# =============================================================================
# Validate flag combinations -- fail loudly, never silently do something else
# =============================================================================
def _die(msg):
    logger.error(msg)
    raise SystemExit(f"[config error] {msg}")

if N_WINDOWS < 1:
    _die(f"--n_windows must be >= 1, got {N_WINDOWS}")

if TRANSFER_MODE == 'whole' and N_WINDOWS != 1:
    _die("--transfer_mode whole is the naive whole-network transfer and is only defined "
         f"for single-window runs; got --n_windows {N_WINDOWS}. Use --n_windows 1 "
         "(and a source that was itself pretrained with --n_windows 1), or use "
         "--transfer_mode matched.")

if TRANSFER_MODE == 'misaligned' and N_WINDOWS < 2:
    _die("--transfer_mode misaligned is a control for multi-window runs (it feeds source "
         f"window 1 into every target window); with --n_windows {N_WINDOWS} it is identical "
         "to matched. Use --n_windows 4, or --transfer_mode whole for K=1.")

if TRANSFER_MODE == 'matched' and N_WINDOWS == 1:
    logger.warning("--transfer_mode matched with --n_windows 1 is the same thing as "
                   "--transfer_mode whole; recording it as matched.")

if BOUND_MODE == 'hard' and args.strategy == 1:
    _die("--bound_mode hard cannot be combined with --strategy 1: strategy 1 loads the "
         "source .h5 wholesale, and a source trained without the bounded head has no "
         "sigmoid output, so boundedness would be silently lost. Use --strategy 2.")

if args.epochs % N_WINDOWS != 0:
    logger.warning(f"epochs={args.epochs} is not divisible by n_windows={N_WINDOWS}; "
                   f"the last window gets the remainder.")

logger.info("="*60)
logger.info("FIXED TRANSFER LEARNING EXPERIMENT (ablation build)")
logger.info(f"Strategy: {args.strategy} - {strategy_names[args.strategy]}")
logger.info(f"TC{args.source_test} → TC{args.target_test}")
logger.info(f"Source dir: {args.source_dir}")
logger.info(f"Epochs: {args.epochs}, LR: {args.lr}")
logger.info(f"[ablation] pcgrad={USE_PCGRAD}, n_windows={N_WINDOWS}, "
            f"transfer_mode={TRANSFER_MODE}, bound_mode={BOUND_MODE}, "
            f"bound_weight={BOUND_WEIGHT}, smoke={args.smoke}")
logger.info("="*60)

# =============================================================================
# Problem parameters
# =============================================================================
T_period = 5
R_flow   = 1.0
R_sphere = 1.0
U        = 1
H        = 1000.0
days     = 5

lmbdleft, lmbdright = -np.pi, np.pi
thtlower, thtupper  = -np.pi/2, np.pi/2
t0, tfinal          = 0, days

lmbd1, tht1 = 5*np.pi/6, 0.0
lmbd2, tht2 = 7*np.pi/6, 0.0

# =============================================================================
# Velocity field
# =============================================================================
def u_wind(lmbd, tht, t):
    lp = lmbd - 2*np.pi*t/T_period
    return ((10*R_flow/T_period)*tf.sin(lp)**2*tf.sin(2*tht)*tf.cos(np.pi*t/T_period)
            + (2*np.pi*R_flow/T_period)*tf.cos(tht)) / U

def v_wind(lmbd, tht, t):
    lp = lmbd - 2*np.pi*t/T_period
    return (10*R_flow/T_period)*tf.sin(2*lp)*tf.cos(tht)*tf.cos(np.pi*t/T_period) / U

# =============================================================================
# Initial conditions
# =============================================================================
def great_circle_distance(lmbd, tht, lc, tc):
    return R_sphere * np.arccos(np.clip(
        np.sin(tc)*np.sin(tht) + np.cos(tc)*np.cos(tht)*np.cos(lmbd - lc), -1, 1))

def make_h0(test_case):
    if test_case == 1:  # Gaussian hills
        hmax, b = 0.95 * H, 5.0
        def cartesian(lm, th):
            return (R_sphere*np.cos(th)*np.cos(lm),
                    R_sphere*np.cos(th)*np.sin(lm),
                    R_sphere*np.sin(th))
        X1,Y1,Z1 = cartesian(lmbd1, tht1)
        X2,Y2,Z2 = cartesian(lmbd2, tht2)
        def h0(lm, th):
            X,Y,Z = cartesian(lm, th)
            h1 = hmax*np.exp(-b*((X-X1)**2+(Y-Y1)**2+(Z-Z1)**2))
            h2 = hmax*np.exp(-b*((X-X2)**2+(Y-Y2)**2+(Z-Z2)**2))
            return (h1+h2)/H

    elif test_case == 2:  # Cosine bells
        hmax, r_base = 1.0*H, 0.5
        b_bg, c_amp  = 0.1*H, 0.9*H
        def h0(lm, th):
            r1 = great_circle_distance(lm, th, lmbd1, tht1)
            r2 = great_circle_distance(lm, th, lmbd2, tht2)
            bell1 = np.where(r1<r_base, (hmax/2)*(1+np.cos(np.pi*r1/r_base)), 0.0)
            bell2 = np.where(r2<r_base, (hmax/2)*(1+np.cos(np.pi*r2/r_base)), 0.0)
            return (b_bg + c_amp*(bell1+bell2)/hmax) / H

    elif test_case == 3:  # Slotted cylinders
        r_base = 0.5
        b_bg   = 0.1*H
        c_amp  = 1.0*H
        slot_w = r_base/(6*R_sphere)
        slot_d = (5/12)*r_base/R_sphere
        def periodic_diff(lm, lc):
            return np.mod(lm - lc + np.pi, 2*np.pi) - np.pi
        def h0(lm, th):
            lm = np.asarray(lm); th = np.asarray(th)
            r1 = np.asarray(great_circle_distance(lm, th, lmbd1, tht1))
            r2 = np.asarray(great_circle_distance(lm, th, lmbd2, tht2))
            res = np.full_like(lm, b_bg, dtype=np.float64)
            d1 = periodic_diff(lm, lmbd1)
            s1 = np.abs(d1) < slot_w
            cyl1 = (r1<=r_base) & (~s1 | (s1 & ((th-tht1) < -slot_d)))
            d2 = periodic_diff(lm, lmbd2)
            s2 = np.abs(d2) < slot_w
            cyl2 = (r2<=r_base) & (~s2 | (s2 & ((th-tht2) > slot_d)))
            res = np.where(cyl1|cyl2, c_amp, res)
            return res / H
    return h0

h0_target = make_h0(args.target_test)

# =============================================================================
# Physical bounds from the analytic initial condition (maximum principle)
# =============================================================================
# Pure advection creates no new extrema, so h(t) must stay inside [min h0, max h0].
# Derived ONCE, here, from the TARGET test case's analytic h0 on a dense grid -- the
# soft penalty and the hard sigmoid head both read these, so they cannot disagree.
def analytic_bounds(h0_func, m=721, n=361):
    xg = np.linspace(lmbdleft, lmbdright, m)
    yg = np.linspace(thtlower, thtupper, n)
    Xg, Yg = np.meshgrid(xg, yg, indexing='ij')
    vals = np.asarray(h0_func(Xg, Yg), dtype=np.float64)
    return float(vals.min()), float(vals.max())

H_MIN, H_MAX = analytic_bounds(h0_target)
logger.info(f"[bounds] analytic h0 range for target TC{args.target_test}: "
            f"h_min={H_MIN:.6f}, h_max={H_MAX:.6f} (x H = {H*H_MIN:.1f}, {H*H_MAX:.1f})")

# Start the hard head at sigmoid(z) ~= 0.1, i.e. h ~= h_min + 0.1*(h_max-h_min): low,
# near the background value, but off the saturated tail (h == h_min needs z -> -inf,
# which is a dead start).
SIGMOID_INIT = 0.1
OUT_BIAS_INIT = float(np.log(SIGMOID_INIT / (1.0 - SIGMOID_INIT)))

# =============================================================================
# Custom Keras layers
# =============================================================================
class PeriodicSphere(tf.keras.layers.Layer):
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
    def call(self, inputs):
        return tf.concat([tf.cos(inputs[1])*tf.cos(inputs[0]),
                          tf.cos(inputs[1])*tf.sin(inputs[0]),
                          tf.sin(inputs[1])], axis=1)

class Normalize(tf.keras.layers.Layer):
    def __init__(self, xmin, xmax, **kwargs):
        super().__init__(**kwargs)
        self.xmin = xmin
        self.xmax = xmax
    def call(self, inputs):
        return 2.0*(inputs-self.xmin)/(self.xmax-self.xmin)-1.0
    def get_config(self):
        cfg = super().get_config()
        cfg.update({'xmin': self.xmin, 'xmax': self.xmax})
        return cfg

class AdaptiveActivation(tf.keras.layers.Layer):
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.a = tf.Variable(tf.ones((1,), dtype=tf.float64), trainable=True)
    def call(self, inputs):
        return tf.math.tanh(self.a * inputs)

class BoundedOutput(tf.keras.layers.Layer):
    """Hard maximum-principle head: h = h_min + (h_max - h_min) * sigmoid(z).

    Boundedness holds by construction at every step of training. The PDE residual is
    differentiated through this sigmoid by autodiff, so the physics loss sees the
    composed map (extra chain-rule factor sigmoid'(z) -- smooth, positive, and small
    exactly where the field is pinned against a bound).
    """
    def __init__(self, h_min, h_max, **kwargs):
        super().__init__(**kwargs)
        self.h_min = h_min
        self.h_max = h_max
    def call(self, inputs):
        return self.h_min + (self.h_max - self.h_min) * tf.math.sigmoid(inputs)
    def get_config(self):
        cfg = super().get_config()
        cfg.update({'h_min': self.h_min, 'h_max': self.h_max})
        return cfg

CUSTOM_OBJECTS = {
    'PeriodicSphere': PeriodicSphere,
    'Normalize': Normalize,
    'AdaptiveActivation': AdaptiveActivation,
    'BoundedOutput': BoundedOutput
}

# =============================================================================
# Build model (fresh)
# =============================================================================
def build_model(t_min, t_max, n_units=64, n_layers=6, bound_mode=None):
    """Build a fresh model with proper Normalize bounds."""
    inp1 = tf.keras.layers.Input(shape=(1,))
    b1 = Normalize(t_min, t_max)(inp1)

    inp2 = tf.keras.layers.Input(shape=(1,))
    inp3 = tf.keras.layers.Input(shape=(1,))
    b23 = PeriodicSphere()([inp2, inp3])

    b = tf.keras.layers.Concatenate()([b1, b23])

    for i in range(n_layers):
        b = tf.keras.layers.Dense(n_units, 'tanh', kernel_initializer='glorot_normal')(b)

    if bound_mode is None:
        bound_mode = BOUND_MODE

    if bound_mode == 'hard':
        # Raw linear output z (with a bias, unlike the unbounded head), then the
        # bounded transform.
        z = tf.keras.layers.Dense(1, activation='linear', use_bias=True,
                                  bias_initializer=tf.keras.initializers.Constant(OUT_BIAS_INIT))(b)
        out = BoundedOutput(H_MIN, H_MAX)(z)
    else:
        out = tf.keras.layers.Dense(1, activation='linear', use_bias=False)(b)

    return tf.keras.Model([inp1, inp2, inp3], out)

# =============================================================================
# Source checkpoint resolution (this is where transfer_mode lives)
# =============================================================================
def source_ckpt_for_window(k):
    """Path of the source checkpoint that target window k should start from.

    matched    : window k  <- source window k   (temporally aligned; the TAPT claim)
    whole      : K == 1, so this is just source window 1 = the whole source network
    misaligned : every target window <- source window 1 (deliberate control: the same
                 amount of pretrained weight, but the wrong time window)
    """
    j = 1 if TRANSFER_MODE == 'misaligned' else k
    return os.path.join(args.source_dir, f"model{j}_test{args.source_test}.h5")

def copy_dense_weights(new_model, pretrained, tag=""):
    """Copy Dense-layer weights (hidden layers + output head) from pretrained.

    Skips the Normalize layer by construction (it is not Dense) so the target window
    keeps its own time normalisation. A shape mismatch is reported, not swallowed --
    it happens legitimately when the source has an unbiased output head and the target
    has the bounded (biased) one, in which case the head simply starts fresh.
    """
    n_ok = 0
    for new_layer, pre_layer in zip(new_model.layers, pretrained.layers):
        if isinstance(new_layer, tf.keras.layers.Dense):
            try:
                new_layer.set_weights(pre_layer.get_weights())
                n_ok += 1
                logger.info(f"  Copied weights: {new_layer.name}")
            except Exception as e:
                logger.warning(f"  Could NOT copy weights into {new_layer.name} "
                               f"(left at its initialisation): {e}")
    logger.info(f"{tag} copied {n_ok} Dense layers from source")
    return n_ok

def load_weights_tolerant(new_model, path, tag=""):
    """set_weights() from a checkpoint, falling back to a per-Dense copy on mismatch.

    The fallback only ever triggers when architectures differ, i.e. when the bounded
    head is switched on for a target whose source was trained without it.
    """
    pretrained = tf.keras.models.load_model(path, custom_objects=CUSTOM_OBJECTS)
    try:
        new_model.set_weights(pretrained.get_weights())
        logger.info(f"{tag} loaded all weights from {path}")
    except Exception as e:
        logger.warning(f"{tag} set_weights failed for {path} ({e}); "
                       f"falling back to a per-Dense copy.")
        copy_dense_weights(new_model, pretrained, tag=tag)

# =============================================================================
# Collocation points
# =============================================================================
def generate_collocation_points(N_pde, N_iv):
    """Generate PDE and IC collocation points."""
    txy_min = np.array([t0, lmbdleft, 0])
    txy_max = np.array([tfinal, lmbdright, 1])

    pts = txy_min + (txy_max - txy_min)*lhs(3, N_pde)
    t_p = pts[:,0]; x_p = pts[:,1]
    y_p = np.arccos(1-2*pts[:,2]) + thtlower
    pdes = np.column_stack([t_p, x_p, y_p]).astype(np.float64)
    pdes = pdes[np.argsort(pdes[:,0])]

    ip = txy_min[1:] + (txy_max[1:] - txy_min[1:])*lhs(2, N_iv)
    x_i = ip[:,0]; y_i = np.arccos(1-2*ip[:,1]) + thtlower
    t_i = np.zeros_like(x_i) + t0
    inits = np.column_stack([t_i, x_i, y_i]).astype(np.float64)

    return pdes, inits

# =============================================================================
# Training step with PCGrad
# =============================================================================
@tf.function
def train_step(pdes_batch, inits_batch, model):
    """PCGrad training step (no IC weighting)."""
    t_p, x_p, y_p = pdes_batch[:,:1], pdes_batch[:,1:2], pdes_batch[:,2:3]
    t_i, x_i, y_i = inits_batch[:,:1], inits_batch[:,1:2], inits_batch[:,2:3]
    h_i = inits_batch[:,3:4]

    with tf.GradientTape(persistent=True) as tape:
        with tf.GradientTape() as tape2:
            tape2.watch([t_p, x_p, y_p])
            h = model([t_p, x_p, y_p], training=True)
        dhdt, dhdx, dhdy = tape2.gradient(h, [t_p, x_p, y_p])

        eqn = dhdt + u_wind(x_p,y_p,t_p)/tf.cos(y_p)*dhdx + v_wind(x_p,y_p,t_p)*dhdy
        PDEloss = tf.reduce_mean(tf.square(eqn))

        h_pred = model([t_i, x_i, y_i], training=True)
        ICloss = tf.reduce_mean(tf.square(h_i - h_pred))

        # Soft maximum-principle penalty, folded into the PDE-side objective so PCGrad
        # keeps seeing exactly two objectives (no third projection axis).
        if BOUND_MODE == 'soft':
            over = tf.nn.relu(h - H_MAX)
            under = tf.nn.relu(H_MIN - h)
            BOUNDloss = tf.reduce_mean(tf.square(over) + tf.square(under))
            PDEobjective = PDEloss + BOUND_WEIGHT * BOUNDloss
        else:
            BOUNDloss = tf.constant(0.0, dtype=PDEloss.dtype)
            PDEobjective = PDEloss

    gPDE = tape.gradient(PDEobjective, model.trainable_variables)
    gIC = tape.gradient(ICloss, model.trainable_variables)
    del tape

    # Filter None gradients
    gPDE = [g if g is not None else tf.zeros_like(v)
            for g, v in zip(gPDE, model.trainable_variables)]
    gIC = [g if g is not None else tf.zeros_like(v)
           for g, v in zip(gIC, model.trainable_variables)]

    if USE_PCGRAD:
        gPDE_f = tf.concat([tf.reshape(g, [-1]) for g in gPDE], axis=0)
        gIC_f = tf.concat([tf.reshape(g, [-1]) for g in gIC], axis=0)

        # PCGrad projection
        if tf.reduce_sum(gIC_f * gPDE_f) < 0:
            if tf.random.uniform([1]) < 0.5:
                proj = tf.reduce_sum(gPDE_f * gIC_f) / (tf.reduce_sum(tf.square(gIC_f)) + 1e-12)
                gPDE = [gp - proj * gi for gp, gi in zip(gPDE, gIC)]
            else:
                proj = tf.reduce_sum(gPDE_f * gIC_f) / (tf.reduce_sum(tf.square(gPDE_f)) + 1e-12)
                gIC = [gi - proj * gp for gp, gi in zip(gPDE, gIC)]

    # Ablation --no_pcgrad: no projection, just the summed gradients = grad(L_PDE + L_IC)
    grads = [gp + gi for gp, gi in zip(gPDE, gIC)]

    return PDEloss, ICloss, BOUNDloss, grads

# =============================================================================
# Strategy 1: Multi-Model TL (use all K pretrained models)
# =============================================================================
def train_multimodel_tl(pde_points, inits, epochs, lr, source_dir, source_test):
    """
    Multi-model TL: Load each of the K pretrained models for its time window.
    Train each model on target IC while preserving time normalization.
    """
    logger.info("Strategy 1: Multi-Model Transfer Learning")
    logger.info(f"Loading pretrained models from {source_dir} (transfer_mode={TRANSFER_MODE})")

    N_pde = len(pde_points)
    N_iv = len(inits)
    bs_pde = N_pde // 10
    bs_iv = N_iv // 10

    n_windows = N_WINDOWS
    epw = epochs // n_windows
    model_boundaries = [i * epw for i in range(n_windows)] + [epochs]
    nr_bounds = n_windows
    k = 0

    t_init, x_init, y_init = inits[:,0], inits[:,1], inits[:,2]

    loss_history = np.zeros(epochs)
    pde_loss_history = np.zeros(epochs)
    ic_loss_history = np.zeros(epochs)
    bound_loss_history = np.zeros(epochs)

    start = time_module.time()
    model = None
    saved_models = []

    for i in range(epochs):
        if np.mod(i, model_boundaries[k]) == 0:
            k += 1

            if k == 1:
                h_init_vals = h0_target(x_init, y_init)
            else:
                t_init = (k-1) * tfinal / nr_bounds + np.zeros_like(t_init)
                h_init_vals = model([
                    np.expand_dims(t_init, 1),
                    np.expand_dims(x_init, 1),
                    np.expand_dims(y_init, 1)
                ])[:,0].numpy()

                # Save previous TL model
                fname = os.path.join(args.output_dir, f"tl_model{k-1}_tc{args.target_test}.h5")
                model.save(fname)
                saved_models.append(fname)
                logger.info(f"Saved {fname}")

            inits_w = np.column_stack([t_init, x_init, y_init, h_init_vals])
            ds_iv = (tf.data.Dataset.from_tensor_slices(inits_w)
                     .cache().shuffle(N_iv).batch(bs_iv))

            N_s = k * N_pde // nr_bounds
            N_s_ = (k-1) * N_pde // nr_bounds
            pts = pde_points[N_s_:N_s]
            t_min, t_max = pts[:,0].min(), pts[:,0].max()

            ds_pde = (tf.data.Dataset.from_tensor_slices(pts)
                      .cache().shuffle(N_s - N_s_).batch(bs_pde))
            ds = tf.data.Dataset.zip((ds_pde, ds_iv)).prefetch(tf.data.AUTOTUNE)

            # Load pretrained model for this window
            pretrained_path = source_ckpt_for_window(k)
            if os.path.exists(pretrained_path):
                logger.info(f"Loading pretrained model: {pretrained_path} "
                            f"(window {k}, transfer_mode={TRANSFER_MODE})")
                model = tf.keras.models.load_model(pretrained_path, custom_objects=CUSTOM_OBJECTS)
                # Make all layers trainable for fine-tuning
                for layer in model.layers:
                    layer.trainable = True
            else:
                logger.warning(f"Pretrained model not found: {pretrained_path}")
                logger.warning("Building fresh model instead")
                model = build_model(t_min, t_max, n_units=args.n_units, n_layers=args.n_layers)

            opt = tf.keras.optimizers.Adam(lr)
            logger.info(f"[TL] Window {k}: t_init={t_init[0]:.2f}, interval [{t_min:.2f}, {t_max:.2f}]")

        # Mini-batch training
        nr_batches = 0
        epoch_pde = 0.0
        epoch_ic = 0.0
        epoch_bnd = 0.0

        for (pb, ib) in ds:
            PDEloss, ICloss, BOUNDloss, grads = train_step(pb, ib, model)
            opt.apply_gradients(zip(grads, model.trainable_variables))
            epoch_pde += float(PDEloss)
            epoch_ic += float(ICloss)
            epoch_bnd += float(BOUNDloss)
            nr_batches += 1

        nb = max(nr_batches, 1)
        pde_loss_history[i] = epoch_pde / nb
        ic_loss_history[i] = epoch_ic / nb
        bound_loss_history[i] = epoch_bnd / nb
        loss_history[i] = pde_loss_history[i] + ic_loss_history[i]

        if i % 100 == 0:
            elapsed = time_module.time() - start
            eta = (elapsed / (i + 1)) * (epochs - i - 1) if i > 0 else 0
            logger.info(f"[TL-S1] Epoch {i:>5}/{epochs} | PDE={pde_loss_history[i]:.4e} "
                        f"IC={ic_loss_history[i]:.4e} BND={bound_loss_history[i]:.4e} | {elapsed/60:.1f}min")

    # Save final model
    fname = os.path.join(args.output_dir, f"tl_model{k}_tc{args.target_test}.h5")
    model.save(fname)
    saved_models.append(fname)
    logger.info(f"Saved final model: {fname}")

    train_time = time_module.time() - start
    logger.info(f"[TL-S1] Complete in {train_time/60:.2f} min")

    histories = {"total": loss_history, "pde": pde_loss_history,
                 "ic": ic_loss_history, "bound": bound_loss_history}
    return model, histories, train_time, saved_models, nr_bounds

# =============================================================================
# Strategy 2: Unfreeze Normalize Layer
# =============================================================================
def train_unfreeze_normalize(pde_points, inits, epochs, lr, source_dir, source_test):
    """
    Load pretrained weights but keep Normalize layer trainable.
    Rebuild model with new Normalize bounds per window, copy other weights.
    """
    logger.info("Strategy 2: Unfreeze Normalize Layer")

    N_pde = len(pde_points)
    N_iv = len(inits)
    bs_pde = N_pde // 10
    bs_iv = N_iv // 10

    n_windows = N_WINDOWS
    epw = epochs // n_windows
    model_boundaries = [i * epw for i in range(n_windows)] + [epochs]
    nr_bounds = n_windows
    k = 0

    t_init, x_init, y_init = inits[:,0], inits[:,1], inits[:,2]

    loss_history = np.zeros(epochs)
    pde_loss_history = np.zeros(epochs)
    ic_loss_history = np.zeros(epochs)
    bound_loss_history = np.zeros(epochs)

    start = time_module.time()
    model = None
    saved_models = []

    for i in range(epochs):
        if np.mod(i, model_boundaries[k]) == 0:
            k += 1

            if k == 1:
                h_init_vals = h0_target(x_init, y_init)
            else:
                t_init = (k-1) * tfinal / nr_bounds + np.zeros_like(t_init)
                h_init_vals = model([
                    np.expand_dims(t_init, 1),
                    np.expand_dims(x_init, 1),
                    np.expand_dims(y_init, 1)
                ])[:,0].numpy()

                fname = os.path.join(args.output_dir, f"tl_model{k-1}_tc{args.target_test}.h5")
                model.save(fname)
                saved_models.append(fname)
                logger.info(f"Saved {fname}")

            inits_w = np.column_stack([t_init, x_init, y_init, h_init_vals])
            ds_iv = (tf.data.Dataset.from_tensor_slices(inits_w)
                     .cache().shuffle(N_iv).batch(bs_iv))

            N_s = k * N_pde // nr_bounds
            N_s_ = (k-1) * N_pde // nr_bounds
            pts = pde_points[N_s_:N_s]
            t_min, t_max = pts[:,0].min(), pts[:,0].max()

            ds_pde = (tf.data.Dataset.from_tensor_slices(pts)
                      .cache().shuffle(N_s - N_s_).batch(bs_pde))
            ds = tf.data.Dataset.zip((ds_pde, ds_iv)).prefetch(tf.data.AUTOTUNE)

            # Build NEW model with correct Normalize bounds
            model = build_model(t_min, t_max, n_units=args.n_units, n_layers=args.n_layers)

            # Load pretrained weights (except Normalize which has new bounds)
            pretrained_path = source_ckpt_for_window(k)
            if os.path.exists(pretrained_path):
                logger.info(f"Loading pretrained weights from: {pretrained_path} "
                            f"(window {k}, transfer_mode={TRANSFER_MODE})")
                pretrained = tf.keras.models.load_model(pretrained_path, custom_objects=CUSTOM_OBJECTS)

                # Copy weights for Dense layers only (skip Normalize)
                copy_dense_weights(model, pretrained, tag="[TL-S2]")
            else:
                logger.warning(f"Pretrained model not found: {pretrained_path}")

            opt = tf.keras.optimizers.Adam(lr)
            logger.info(f"[TL-S2] Window {k}: t_init={t_init[0]:.2f}, interval [{t_min:.2f}, {t_max:.2f}]")

        nr_batches = 0
        epoch_pde = 0.0
        epoch_ic = 0.0
        epoch_bnd = 0.0

        for (pb, ib) in ds:
            PDEloss, ICloss, BOUNDloss, grads = train_step(pb, ib, model)
            opt.apply_gradients(zip(grads, model.trainable_variables))
            epoch_pde += float(PDEloss)
            epoch_ic += float(ICloss)
            epoch_bnd += float(BOUNDloss)
            nr_batches += 1

        nb = max(nr_batches, 1)
        pde_loss_history[i] = epoch_pde / nb
        ic_loss_history[i] = epoch_ic / nb
        bound_loss_history[i] = epoch_bnd / nb
        loss_history[i] = pde_loss_history[i] + ic_loss_history[i]

        if i % 100 == 0:
            elapsed = time_module.time() - start
            eta = (elapsed / (i + 1)) * (epochs - i - 1) if i > 0 else 0
            logger.info(f"[TL-S2] Epoch {i:>5}/{epochs} | PDE={pde_loss_history[i]:.4e} "
                        f"IC={ic_loss_history[i]:.4e} BND={bound_loss_history[i]:.4e} | {elapsed/60:.1f}min")

    fname = os.path.join(args.output_dir, f"tl_model{k}_tc{args.target_test}.h5")
    model.save(fname)
    saved_models.append(fname)
    logger.info(f"Saved final model: {fname}")

    train_time = time_module.time() - start
    logger.info(f"[TL-S2] Complete in {train_time/60:.2f} min")

    histories = {"total": loss_history, "pde": pde_loss_history,
                 "ic": ic_loss_history, "bound": bound_loss_history}
    return model, histories, train_time, saved_models, nr_bounds

# =============================================================================
# Strategy 3: Full Fine-tuning
# =============================================================================
def train_full_finetune(pde_points, inits, epochs, lr, source_dir, source_test):
    """
    Full fine-tuning: Load pretrained model, all layers trainable.
    Use multi-model approach with weight inheritance between windows.
    """
    logger.info("Strategy 3: Full Fine-tuning")

    N_pde = len(pde_points)
    N_iv = len(inits)
    bs_pde = N_pde // 10
    bs_iv = N_iv // 10

    n_windows = N_WINDOWS
    epw = epochs // n_windows
    model_boundaries = [i * epw for i in range(n_windows)] + [epochs]
    nr_bounds = n_windows
    k = 0

    t_init, x_init, y_init = inits[:,0], inits[:,1], inits[:,2]

    loss_history = np.zeros(epochs)
    pde_loss_history = np.zeros(epochs)
    ic_loss_history = np.zeros(epochs)
    bound_loss_history = np.zeros(epochs)

    start = time_module.time()
    model = None
    saved_models = []

    for i in range(epochs):
        if np.mod(i, model_boundaries[k]) == 0:
            k += 1

            if k == 1:
                h_init_vals = h0_target(x_init, y_init)
            else:
                t_init = (k-1) * tfinal / nr_bounds + np.zeros_like(t_init)
                h_init_vals = model([
                    np.expand_dims(t_init, 1),
                    np.expand_dims(x_init, 1),
                    np.expand_dims(y_init, 1)
                ])[:,0].numpy()

                fname = os.path.join(args.output_dir, f"tl_model{k-1}_tc{args.target_test}.h5")
                model.save(fname)
                saved_models.append(fname)
                logger.info(f"Saved {fname}")

            inits_w = np.column_stack([t_init, x_init, y_init, h_init_vals])
            ds_iv = (tf.data.Dataset.from_tensor_slices(inits_w)
                     .cache().shuffle(N_iv).batch(bs_iv))

            N_s = k * N_pde // nr_bounds
            N_s_ = (k-1) * N_pde // nr_bounds
            pts = pde_points[N_s_:N_s]
            t_min, t_max = pts[:,0].min(), pts[:,0].max()

            ds_pde = (tf.data.Dataset.from_tensor_slices(pts)
                      .cache().shuffle(N_s - N_s_).batch(bs_pde))
            ds = tf.data.Dataset.zip((ds_pde, ds_iv)).prefetch(tf.data.AUTOTUNE)

            # Build new model with correct Normalize bounds
            model = build_model(t_min, t_max, n_units=args.n_units, n_layers=args.n_layers)

            # First window: load from pretrained source
            # Subsequent windows: load from previous TL model
            if k == 1:
                pretrained_path = source_ckpt_for_window(k)
            else:
                pretrained_path = saved_models[-1]  # Previous TL model

            if os.path.exists(pretrained_path):
                logger.info(f"Loading weights from: {pretrained_path}")
                # Copy all trainable weights (tolerant: falls back to a per-Dense copy
                # if the bounded head changed the architecture)
                load_weights_tolerant(model, pretrained_path, tag="[TL-S3]")
            else:
                logger.warning(f"Model not found: {pretrained_path}")

            opt = tf.keras.optimizers.Adam(lr)
            logger.info(f"[TL-S3] Window {k}: t_init={t_init[0]:.2f}, interval [{t_min:.2f}, {t_max:.2f}]")

        nr_batches = 0
        epoch_pde = 0.0
        epoch_ic = 0.0
        epoch_bnd = 0.0

        for (pb, ib) in ds:
            PDEloss, ICloss, BOUNDloss, grads = train_step(pb, ib, model)
            opt.apply_gradients(zip(grads, model.trainable_variables))
            epoch_pde += float(PDEloss)
            epoch_ic += float(ICloss)
            epoch_bnd += float(BOUNDloss)
            nr_batches += 1

        nb = max(nr_batches, 1)
        pde_loss_history[i] = epoch_pde / nb
        ic_loss_history[i] = epoch_ic / nb
        bound_loss_history[i] = epoch_bnd / nb
        loss_history[i] = pde_loss_history[i] + ic_loss_history[i]

        if i % 100 == 0:
            elapsed = time_module.time() - start
            logger.info(f"[TL-S3] Epoch {i:>5}/{epochs} | PDE={pde_loss_history[i]:.4e} "
                        f"IC={ic_loss_history[i]:.4e} BND={bound_loss_history[i]:.4e} | {elapsed/60:.1f}min")

    fname = os.path.join(args.output_dir, f"tl_model{k}_tc{args.target_test}.h5")
    model.save(fname)
    saved_models.append(fname)
    logger.info(f"Saved final model: {fname}")

    train_time = time_module.time() - start
    logger.info(f"[TL-S3] Complete in {train_time/60:.2f} min")

    histories = {"total": loss_history, "pde": pde_loss_history,
                 "ic": ic_loss_history, "bound": bound_loss_history}
    return model, histories, train_time, saved_models, nr_bounds

# =============================================================================
# Scratch training (baseline)
# =============================================================================
def train_scratch(pde_points, inits, epochs, lr):
    """Train from scratch (baseline comparison)."""
    logger.info("Training scratch model (baseline)")

    N_pde = len(pde_points)
    N_iv = len(inits)
    bs_pde = N_pde // 10
    bs_iv = N_iv // 10

    n_windows = N_WINDOWS
    epw = epochs // n_windows
    model_boundaries = [i * epw for i in range(n_windows)] + [epochs]
    nr_bounds = n_windows
    k = 0

    t_init, x_init, y_init = inits[:,0], inits[:,1], inits[:,2]

    loss_history = np.zeros(epochs)
    pde_loss_history = np.zeros(epochs)
    ic_loss_history = np.zeros(epochs)
    bound_loss_history = np.zeros(epochs)

    start = time_module.time()
    model = None
    saved_models = []

    for i in range(epochs):
        if np.mod(i, model_boundaries[k]) == 0:
            k += 1

            if k == 1:
                h_init_vals = h0_target(x_init, y_init)
            else:
                t_init = (k-1) * tfinal / nr_bounds + np.zeros_like(t_init)
                h_init_vals = model([
                    np.expand_dims(t_init, 1),
                    np.expand_dims(x_init, 1),
                    np.expand_dims(y_init, 1)
                ])[:,0].numpy()

                fname = os.path.join(args.output_dir, f"scratch_model{k-1}_tc{args.target_test}.h5")
                model.save(fname)
                saved_models.append(fname)
                logger.info(f"Saved {fname}")

            inits_w = np.column_stack([t_init, x_init, y_init, h_init_vals])
            ds_iv = (tf.data.Dataset.from_tensor_slices(inits_w)
                     .cache().shuffle(N_iv).batch(bs_iv))

            N_s = k * N_pde // nr_bounds
            N_s_ = (k-1) * N_pde // nr_bounds
            pts = pde_points[N_s_:N_s]
            t_min, t_max = pts[:,0].min(), pts[:,0].max()

            ds_pde = (tf.data.Dataset.from_tensor_slices(pts)
                      .cache().shuffle(N_s - N_s_).batch(bs_pde))
            ds = tf.data.Dataset.zip((ds_pde, ds_iv)).prefetch(tf.data.AUTOTUNE)

            # Build fresh model
            opt = tf.keras.optimizers.Adam(lr)
            model = build_model(t_min, t_max, n_units=args.n_units, n_layers=args.n_layers)

            # Copy weights from previous window
            if k > 1:
                prev_model = tf.keras.models.load_model(saved_models[-1], custom_objects=CUSTOM_OBJECTS)
                model.set_weights(prev_model.get_weights())

            logger.info(f"[Scratch] Window {k}: t_init={t_init[0]:.2f}, interval [{t_min:.2f}, {t_max:.2f}]")

        nr_batches = 0
        epoch_pde = 0.0
        epoch_ic = 0.0
        epoch_bnd = 0.0

        for (pb, ib) in ds:
            PDEloss, ICloss, BOUNDloss, grads = train_step(pb, ib, model)
            opt.apply_gradients(zip(grads, model.trainable_variables))
            epoch_pde += float(PDEloss)
            epoch_ic += float(ICloss)
            epoch_bnd += float(BOUNDloss)
            nr_batches += 1

        nb = max(nr_batches, 1)
        pde_loss_history[i] = epoch_pde / nb
        ic_loss_history[i] = epoch_ic / nb
        bound_loss_history[i] = epoch_bnd / nb
        loss_history[i] = pde_loss_history[i] + ic_loss_history[i]

        if i % 100 == 0:
            elapsed = time_module.time() - start
            logger.info(f"[Scratch] Epoch {i:>5}/{epochs} | PDE={pde_loss_history[i]:.4e} "
                        f"IC={ic_loss_history[i]:.4e} BND={bound_loss_history[i]:.4e} | {elapsed/60:.1f}min")

    fname = os.path.join(args.output_dir, f"scratch_model{k}_tc{args.target_test}.h5")
    model.save(fname)
    saved_models.append(fname)
    logger.info(f"Saved final model: {fname}")

    train_time = time_module.time() - start
    logger.info(f"[Scratch] Complete in {train_time/60:.2f} min")

    histories = {"total": loss_history, "pde": pde_loss_history,
                 "ic": ic_loss_history, "bound": bound_loss_history}
    return model, histories, train_time, saved_models, nr_bounds

# =============================================================================
# Prediction
# =============================================================================
def predict_multimodel(saved_models, nr_models, l=6, m=150, n=75):
    """Predict using multiple models (one per time window)."""
    t_arr = np.linspace(t0, tfinal, l)
    x_arr = np.linspace(lmbdleft, lmbdright, m)
    y_arr = np.linspace(thtlower, thtupper, n)
    T_g, X_g, Y_g = np.meshgrid(t_arr, x_arr, y_arr, indexing='ij')

    h = np.zeros((l, m, n))
    steps_per_model = max(l // nr_models, 1)

    for i in range(nr_models):
        model = tf.keras.models.load_model(saved_models[i], custom_objects=CUSTOM_OBJECTS)

        t_start = i * steps_per_model
        t_end = (i + 1) * steps_per_model if i < nr_models - 1 else l

        for t_idx in range(t_start, t_end):
            tt = np.full((m*n,), t_arr[t_idx]).reshape(-1, 1)
            xx = X_g[t_idx].flatten().reshape(-1, 1)
            yy = Y_g[t_idx].flatten().reshape(-1, 1)
            h[t_idx] = model([tt, xx, yy]).numpy().reshape(m, n)

    return h, t_arr, x_arr, y_arr, X_g, Y_g

# =============================================================================
# Plotting
# =============================================================================
def make_comparison_plots(h_tl, h_scratch, t_arr, x_arr, y_arr, X_g, Y_g,
                          hist_tl, hist_scratch, time_tl, time_scratch, strategy):
    """Generate comparison plots."""
    l, m, n = h_tl.shape

    tc_names = {1: 'Gaussian hills', 2: 'Cosine bells', 3: 'Slotted cylinders'}
    src_name = tc_names[args.source_test]
    tgt_name = tc_names[args.target_test]

    h_init_true = h0_target(
        np.meshgrid(x_arr, y_arr, indexing='ij')[0],
        np.meshgrid(x_arr, y_arr, indexing='ij')[1])

    # Loss comparison
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    ax = axes[0]
    ax.semilogy(hist_tl["pde"], 'b-', linewidth=1.5, label='TL PDE')
    ax.semilogy(hist_tl["ic"], 'b--', linewidth=1.5, label='TL IC')
    ax.semilogy(hist_scratch["pde"], 'r-', linewidth=1.5, label='Scratch PDE')
    ax.semilogy(hist_scratch["ic"], 'r--', linewidth=1.5, label='Scratch IC')
    ax.set_xlabel('Epoch')
    ax.set_ylabel('Loss')
    ax.set_title('PDE and IC Loss')
    ax.legend()
    ax.grid(True, alpha=0.4)

    ax = axes[1]
    ax.semilogy(hist_tl["total"], 'b-', linewidth=2, label=f'TL Strategy {strategy} [{time_tl/60:.1f}min]')
    ax.semilogy(hist_scratch["total"], 'r-', linewidth=2, label=f'Scratch [{time_scratch/60:.1f}min]')
    ax.set_xlabel('Epoch')
    ax.set_ylabel('Total Loss')
    ax.set_title('Total Loss Comparison')
    ax.legend()
    ax.grid(True, alpha=0.4)

    plt.suptitle(f'Strategy {strategy}: {strategy_names[strategy]} | {src_name} → {tgt_name}', fontsize=13)
    plt.tight_layout()
    plt.savefig(os.path.join(args.output_dir, 'loss_comparison.png'), dpi=150, bbox_inches='tight')
    plt.close()

    # Solution comparison
    fig, axes = plt.subplots(2, 3, figsize=(18, 10))
    lmbd_g = np.degrees(X_g[-1])
    lat_g = np.degrees(Y_g[-1])

    im = axes[0,0].contourf(lmbd_g, lat_g, H*h_init_true, 50, cmap='coolwarm')
    axes[0,0].set_title('True IC (= exact at t=T)')
    plt.colorbar(im, ax=axes[0,0])

    err_tl = np.linalg.norm(h_tl[-1]-h_init_true)/(np.linalg.norm(h_init_true)+1e-12)
    im = axes[0,1].contourf(lmbd_g, lat_g, H*h_tl[-1], 50, cmap='coolwarm')
    axes[0,1].set_title(f'TL (L2={err_tl:.3e})')
    plt.colorbar(im, ax=axes[0,1])

    err_sc = np.linalg.norm(h_scratch[-1]-h_init_true)/(np.linalg.norm(h_init_true)+1e-12)
    im = axes[0,2].contourf(lmbd_g, lat_g, H*h_scratch[-1], 50, cmap='coolwarm')
    axes[0,2].set_title(f'Scratch (L2={err_sc:.3e})')
    plt.colorbar(im, ax=axes[0,2])

    err_tl_field = H*(h_tl[-1] - h_init_true)
    err_sc_field = H*(h_scratch[-1] - h_init_true)
    vmax = max(np.abs(err_tl_field).max(), np.abs(err_sc_field).max())

    axes[1,0].axis('off')
    summary_text = (
        f"SUMMARY\n\n"
        f"Strategy: {strategy} - {strategy_names[strategy]}\n\n"
        f"TL:\n  L2 error: {err_tl:.4e}\n  Time: {time_tl/60:.1f} min\n\n"
        f"Scratch:\n  L2 error: {err_sc:.4e}\n  Time: {time_scratch/60:.1f} min\n\n"
    )
    if err_tl < err_sc:
        summary_text += f"TL is {err_sc/err_tl:.2f}x BETTER"
    else:
        summary_text += f"Scratch is {err_tl/err_sc:.2f}x better"

    axes[1,0].text(0.5, 0.5, summary_text, ha='center', va='center', fontsize=11,
                   family='monospace', transform=axes[1,0].transAxes,
                   bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))

    im = axes[1,1].contourf(lmbd_g, lat_g, err_tl_field, 50, cmap='RdBu_r', vmin=-vmax, vmax=vmax)
    axes[1,1].set_title(f'TL Error (max={np.abs(err_tl_field).max():.2f})')
    plt.colorbar(im, ax=axes[1,1])

    im = axes[1,2].contourf(lmbd_g, lat_g, err_sc_field, 50, cmap='RdBu_r', vmin=-vmax, vmax=vmax)
    axes[1,2].set_title(f'Scratch Error (max={np.abs(err_sc_field).max():.2f})')
    plt.colorbar(im, ax=axes[1,2])

    for ax in axes.flatten():
        if ax.has_data():
            ax.set_xlabel('Lon (°)')
            ax.set_ylabel('Lat (°)')

    plt.suptitle(f'Strategy {strategy} | {src_name} → {tgt_name}', fontsize=13)
    plt.tight_layout()
    plt.savefig(os.path.join(args.output_dir, 'solution_comparison.png'), dpi=150, bbox_inches='tight')
    plt.close()

    # Profile comparison
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    lat_idx = n // 2

    axes[0].plot(np.degrees(x_arr), H*h_init_true[:, lat_idx], 'k-', lw=2, label='True IC')
    axes[0].plot(np.degrees(x_arr), H*h_tl[-1, :, lat_idx], 'b-', lw=2, label='TL')
    axes[0].plot(np.degrees(x_arr), H*h_scratch[-1, :, lat_idx], 'r--', lw=2, label='Scratch')
    axes[0].set_xlabel('Longitude (°)')
    axes[0].set_ylabel('h')
    axes[0].set_title('Profile at θ=0° (equator), t=T')
    axes[0].legend()
    axes[0].grid(True, alpha=0.4)

    axes[1].plot(np.degrees(x_arr), H*(h_tl[-1, :, lat_idx] - h_init_true[:, lat_idx]), 'b-', lw=2, label='TL error')
    axes[1].plot(np.degrees(x_arr), H*(h_scratch[-1, :, lat_idx] - h_init_true[:, lat_idx]), 'r--', lw=2, label='Scratch error')
    axes[1].axhline(0, color='k', lw=0.5)
    axes[1].set_xlabel('Longitude (°)')
    axes[1].set_ylabel('Error')
    axes[1].set_title('Error Profile at θ=0°')
    axes[1].legend()
    axes[1].grid(True, alpha=0.4)

    plt.suptitle(f'Profile Comparison | Strategy {strategy}', fontsize=13)
    plt.tight_layout()
    plt.savefig(os.path.join(args.output_dir, 'profile_comparison.png'), dpi=150, bbox_inches='tight')
    plt.close()

    logger.info(f"Saved plots to {args.output_dir}")
    return err_tl, err_sc

# =============================================================================
# Main
# =============================================================================
if __name__ == "__main__":

    # 1. Generate collocation points
    logger.info(f"Generating collocation points for TC{args.target_test}...")
    pde_pts, inits = generate_collocation_points(args.n_pde, args.n_iv)
    logger.info(f"PDE pts: {len(pde_pts)}, IC pts: {len(inits)}")

    # 2. Train TL model based on strategy
    logger.info("\n" + "="*60)
    logger.info(f"TRAINING: TL Strategy {args.strategy}")
    logger.info("="*60)

    if args.strategy == 1:
        tl_model, hist_tl, time_tl, tl_models, nr_models = train_multimodel_tl(
            pde_pts.copy(), inits.copy(), args.epochs, args.lr,
            args.source_dir, args.source_test
        )
    elif args.strategy == 2:
        tl_model, hist_tl, time_tl, tl_models, nr_models = train_unfreeze_normalize(
            pde_pts.copy(), inits.copy(), args.epochs, args.lr,
            args.source_dir, args.source_test
        )
    else:  # strategy == 3
        tl_model, hist_tl, time_tl, tl_models, nr_models = train_full_finetune(
            pde_pts.copy(), inits.copy(), args.epochs, args.lr,
            args.source_dir, args.source_test
        )

    # 3. Train scratch model
    if not args.skip_scratch:
        logger.info("\n" + "="*60)
        logger.info("TRAINING: Scratch (baseline)")
        logger.info("="*60)

        pde_pts2, inits2 = generate_collocation_points(args.n_pde, args.n_iv)
        scratch_model, hist_scratch, time_scratch, scratch_models, _ = train_scratch(
            pde_pts2, inits2, args.epochs, args.lr
        )
    else:
        hist_scratch = None
        time_scratch = 0
        scratch_models = []

    # 4. Predictions
    logger.info("\nGenerating predictions...")
    h_tl, t_arr, x_arr, y_arr, X_g, Y_g = predict_multimodel(tl_models, nr_models)

    if scratch_models:
        h_scratch, *_ = predict_multimodel(scratch_models, nr_models)
    else:
        h_scratch = None

    # 5. Save results
    np.save(os.path.join(args.output_dir, 'predictions_tl.npy'), h_tl)
    np.save(os.path.join(args.output_dir, 'histories_tl.npy'), hist_tl)

    if h_scratch is not None:
        np.save(os.path.join(args.output_dir, 'predictions_scratch.npy'), h_scratch)
        np.save(os.path.join(args.output_dir, 'histories_scratch.npy'), hist_scratch)

    # 6. Plots and summary
    h_init_true = h0_target(
        np.meshgrid(x_arr, y_arr, indexing='ij')[0],
        np.meshgrid(x_arr, y_arr, indexing='ij')[1])

    if h_scratch is not None:
        err_tl, err_sc = make_comparison_plots(
            h_tl, h_scratch, t_arr, x_arr, y_arr, X_g, Y_g,
            hist_tl, hist_scratch, time_tl, time_scratch, args.strategy
        )
    else:
        err_tl = np.linalg.norm(h_tl[-1]-h_init_true)/(np.linalg.norm(h_init_true)+1e-12)
        err_sc = None

    # 7. Summary
    logger.info("\n" + "="*60)
    logger.info("EXPERIMENT COMPLETE")
    logger.info("="*60)
    logger.info(f"Strategy: {args.strategy} - {strategy_names[args.strategy]}")
    logger.info(f"Source: TC{args.source_test} → Target: TC{args.target_test}")
    logger.info(f"Epochs: {args.epochs}, LR: {args.lr}")
    logger.info(f"[ablation] pcgrad={USE_PCGRAD}, n_windows={N_WINDOWS}, "
                f"transfer_mode={TRANSFER_MODE}, bound_mode={BOUND_MODE}")
    logger.info("-"*60)
    logger.info(f"TL L2 error: {err_tl:.4e}")
    logger.info(f"TL time: {time_tl/60:.2f} min")
    logger.info(f"[bounds] TL prediction range over all output times: "
                f"[{h_tl.min():.6f}, {h_tl.max():.6f}] vs allowed [{H_MIN:.6f}, {H_MAX:.6f}]")
    logger.info(f"[bounds] undershoot={max(0.0, H_MIN-h_tl.min())*H:.4f}, "
                f"overshoot={max(0.0, h_tl.max()-H_MAX)*H:.4f} (in physical units)")
    if err_sc is not None:
        logger.info(f"Scratch L2 error: {err_sc:.4e}")
        logger.info(f"Scratch time: {time_scratch/60:.2f} min")
        logger.info("-"*60)
        if err_tl < err_sc:
            logger.info(f"TL is {err_sc/err_tl:.2f}x BETTER than scratch")
        else:
            logger.info(f"Scratch is {err_tl/err_sc:.2f}x better than TL")
    logger.info(f"Output: {args.output_dir}")
    logger.info("="*60)
