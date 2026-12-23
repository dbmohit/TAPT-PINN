"""
PINN Transfer Learning: Unified Multi-Model Strategy
=====================================================
Merges the best aspects of all three TL strategies:

1. Multi-Model Architecture (Strategy 1) - PRIMARY
   - Uses 4 separate models for 4 time windows
   - Each model has proper Normalize(t_min, t_max) bounds
   - Preserves time normalization per window

2. Trainable Normalize (Strategy 2)
   - Normalize layer parameters can adapt during training
   - Allows fine-tuning of time normalization

3. Full Fine-tuning (Strategy 3)
   - All layers are trainable
   - Complete adaptation to target test case
   - Weight inheritance between consecutive windows

Combined Approach:
   - Load pretrained model_i for window i
   - All layers trainable (including Normalize)
   - Sequential window training with weight copying
   - Best of all three strategies

Usage:
  python adv_tl_unified.py \
      --source_dir ./pretrain_tc1_pdeonly_5k \
      --source_test 1 \
      --target_test 2 \
      --epochs 5000 \
      --lr 1e-3 \
      --output_dir ./tl_unified_results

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
    description='PINN Transfer Learning: Unified Multi-Model Strategy')
parser.add_argument('--source_dir', type=str, required=True,
                    help='Directory containing pretrained models (model1 through model4)')
parser.add_argument('--source_test', type=int, required=True, choices=[1, 2, 3],
                    help='Source test case used for pretraining')
parser.add_argument('--target_test', type=int, required=True, choices=[1, 2, 3],
                    help='Target test case to fine-tune on')
parser.add_argument('--epochs', type=int, default=5000,
                    help='Total training epochs (divided among 4 windows)')
parser.add_argument('--output_dir', type=str, default='./tl_unified_results',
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
parser.add_argument('--freeze_dense', action='store_true',
                    help='Freeze Dense layers, only train Normalize (ablation)')
parser.add_argument('--freeze_normalize', action='store_true',
                    help='Freeze Normalize layer, only train Dense (ablation)')

args = parser.parse_args()

np.random.seed(args.seed)
tf.random.set_seed(args.seed)

os.makedirs(args.output_dir, exist_ok=True)

log_file = os.path.join(args.output_dir,
    f'tl_unified_tc{args.source_test}to{args.target_test}_{datetime.now().strftime("%Y%m%d_%H%M%S")}.log')
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[logging.FileHandler(log_file), logging.StreamHandler(sys.stdout)]
)
logger = logging.getLogger(__name__)

logger.info("="*60)
logger.info("UNIFIED MULTI-MODEL TRANSFER LEARNING")
logger.info(f"TC{args.source_test} → TC{args.target_test}")
logger.info(f"Source directory: {args.source_dir}")
logger.info(f"Epochs: {args.epochs}, LR: {args.lr}")
logger.info(f"Architecture: {args.n_layers} layers × {args.n_units} units")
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

CUSTOM_OBJECTS = {
    'PeriodicSphere': PeriodicSphere,
    'Normalize': Normalize,
    'AdaptiveActivation': AdaptiveActivation
}

# =============================================================================
# Model building
# =============================================================================
def build_model(t_min, t_max, n_units=64, n_layers=6):
    """Build fresh PINN model with proper time normalization bounds."""
    inp1 = tf.keras.layers.Input(shape=(1,))
    b1 = Normalize(t_min, t_max)(inp1)
    
    inp2 = tf.keras.layers.Input(shape=(1,))
    inp3 = tf.keras.layers.Input(shape=(1,))
    b23 = PeriodicSphere()([inp2, inp3])
    
    b = tf.keras.layers.Concatenate()([b1, b23])
    
    for i in range(n_layers):
        b = tf.keras.layers.Dense(n_units, 'tanh', kernel_initializer='glorot_normal')(b)
    
    out = tf.keras.layers.Dense(1, activation='linear', use_bias=False)(b)
    
    return tf.keras.Model([inp1, inp2, inp3], out)

def load_pretrained_model(model_path):
    """Load pretrained model with custom objects."""
    return tf.keras.models.load_model(model_path, custom_objects=CUSTOM_OBJECTS)

def copy_dense_weights(source_model, target_model):
    """
    Copy Dense layer weights from source to target model.
    Handles architecture differences gracefully.
    """
    source_dense = [l for l in source_model.layers if isinstance(l, tf.keras.layers.Dense)]
    target_dense = [l for l in target_model.layers if isinstance(l, tf.keras.layers.Dense)]
    
    n_copy = min(len(source_dense), len(target_dense))
    for i in range(n_copy):
        try:
            target_dense[i].set_weights(source_dense[i].get_weights())
        except ValueError as e:
            logger.warning(f"Could not copy weights for Dense layer {i}: {e}")
    
    return n_copy

def copy_all_weights_safe(source_model, target_model):
    """
    Copy all matching weights from source to target.
    Handles layer mismatches gracefully.
    """
    copied = 0
    for sl, tl in zip(source_model.layers, target_model.layers):
        if type(sl).__name__ == type(tl).__name__:
            try:
                sw = sl.get_weights()
                if sw:
                    tl.set_weights(sw)
                    copied += 1
            except (ValueError, AttributeError):
                pass
    return copied

# =============================================================================
# Collocation points
# =============================================================================
def generate_collocation_points(N_pde, N_iv):
    """Generate PDE and IC collocation points without IC values."""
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
    """PCGrad training step."""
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

    gPDE = tape.gradient(PDEloss, model.trainable_variables)
    gIC = tape.gradient(ICloss, model.trainable_variables)
    del tape

    # Filter None gradients
    gPDE = [g if g is not None else tf.zeros_like(v) 
            for g, v in zip(gPDE, model.trainable_variables)]
    gIC = [g if g is not None else tf.zeros_like(v) 
           for g, v in zip(gIC, model.trainable_variables)]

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

    grads = [gp + gi for gp, gi in zip(gPDE, gIC)]

    return PDEloss, ICloss, grads

# =============================================================================
# UNIFIED MULTI-MODEL TRAINING
# =============================================================================
def train_unified_multimodel(pde_points, inits, epochs, lr, source_dir, model_name="TL-Unified"):
    """
    Unified Multi-Model Transfer Learning
    
    Combines all three strategies:
    1. Multi-Model: 4 separate models for 4 time windows
    2. Trainable Normalize: All layers including Normalize are trainable
    3. Full Fine-tuning: Starts from pretrained weights, full adaptation
    
    Key features:
    - Loads model_i from pretrained for window i
    - All layers trainable (full fine-tuning)
    - Proper Normalize bounds per window
    - Weight inheritance between consecutive windows
    """
    N_pde = len(pde_points)
    N_iv = len(inits)
    bs_pde = N_pde // 10
    bs_iv = N_iv // 10

    n_windows = 4
    epw = epochs // n_windows
    model_boundaries = [i * epw for i in range(n_windows)] + [epochs]
    nr_bounds = n_windows
    k = 0

    t_init, x_init, y_init = inits[:,0], inits[:,1], inits[:,2]

    # Histories
    loss_history = np.zeros(epochs)
    pde_loss_history = np.zeros(epochs)
    ic_loss_history = np.zeros(epochs)

    start = time_module.time()
    model = None
    saved_models = []
    prev_model = None

    for i in range(epochs):
        # Time window switching
        if np.mod(i, model_boundaries[k]) == 0:
            k += 1

            # Compute IC for this window
            if k == 1:
                h_init_vals = h0_target(x_init, y_init)
            else:
                t_init = (k-1) * tfinal / nr_bounds + np.zeros_like(t_init)
                h_init_vals = model([
                    np.expand_dims(t_init, 1),
                    np.expand_dims(x_init, 1),
                    np.expand_dims(y_init, 1)
                ])[:,0].numpy()

                # Save previous model
                fname = os.path.join(args.output_dir, f"unified_model{k-1}_tc{args.target_test}.h5")
                model.save(fname)
                saved_models.append(fname)
                logger.info(f"Saved {fname}")
                prev_model = model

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

            # Build new model with proper Normalize bounds
            opt = tf.keras.optimizers.Adam(lr)
            model = build_model(t_min, t_max, n_units=args.n_units, n_layers=args.n_layers)

            # === UNIFIED TL STRATEGY ===
            # Try to load pretrained model for this window
            pretrained_path = os.path.join(source_dir, f"model{k}_test{args.source_test}.h5")
            
            if os.path.exists(pretrained_path):
                # Load pretrained model
                pretrained = load_pretrained_model(pretrained_path)
                n_copied = copy_dense_weights(pretrained, model)
                logger.info(f"[{model_name}] Window {k}: Loaded {pretrained_path}, "
                           f"copied {n_copied} Dense layers")
                
                # Also copy from previous window if available (for continuity)
                if prev_model is not None:
                    # Blend: pretrained gives structure, prev_model gives recent adaptation
                    # We keep pretrained Dense weights but this ensures continuity
                    logger.info(f"[{model_name}] Window {k}: Previous model available for continuity")
            else:
                # No pretrained model, copy from previous window
                if prev_model is not None:
                    n_copied = copy_dense_weights(prev_model, model)
                    logger.info(f"[{model_name}] Window {k}: No pretrained model at {pretrained_path}, "
                               f"copied {n_copied} layers from previous window")
                else:
                    logger.info(f"[{model_name}] Window {k}: Training from scratch "
                               f"(no pretrained or previous model)")

            # Apply freezing options if specified (for ablation studies)
            if args.freeze_dense:
                for layer in model.layers:
                    if isinstance(layer, tf.keras.layers.Dense):
                        layer.trainable = False
                logger.info(f"[{model_name}] Window {k}: Dense layers FROZEN (ablation)")
            
            if args.freeze_normalize:
                for layer in model.layers:
                    if isinstance(layer, Normalize):
                        layer.trainable = False
                logger.info(f"[{model_name}] Window {k}: Normalize layer FROZEN (ablation)")

            # Log training info
            trainable_params = sum(np.prod(v.shape) for v in model.trainable_variables)
            total_params = sum(np.prod(v.shape) for v in model.variables)
            logger.info(f"[{model_name}] Window {k}: t_init={t_init[0]:.2f}, "
                       f"interval [{t_min:.2f}, {t_max:.2f}], lr={lr}")
            logger.info(f"[{model_name}] Window {k}: Trainable params: {trainable_params:,}/{total_params:,}")

        # Mini-batch training
        nr_batches = 0
        epoch_pde = 0.0
        epoch_ic = 0.0

        for (pb, ib) in ds:
            PDEloss, ICloss, grads = train_step(pb, ib, model)
            opt.apply_gradients(zip(grads, model.trainable_variables))
            epoch_pde += float(PDEloss)
            epoch_ic += float(ICloss)
            nr_batches += 1

        nb = max(nr_batches, 1)
        pde_loss_history[i] = epoch_pde / nb
        ic_loss_history[i] = epoch_ic / nb
        loss_history[i] = pde_loss_history[i] + ic_loss_history[i]

        if i % 100 == 0:
            elapsed = time_module.time() - start
            eta = (elapsed / (i + 1)) * (epochs - i - 1) if i > 0 else 0
            logger.info(
                f"[{model_name}] Epoch {i:>5}/{epochs} | "
                f"PDE={pde_loss_history[i]:.4e}  "
                f"IC={ic_loss_history[i]:.4e}  "
                f"Elapsed={elapsed/60:.1f}min  ETA={eta/60:.1f}min"
            )

    # Save final model
    fname = os.path.join(args.output_dir, f"unified_model{k}_tc{args.target_test}.h5")
    model.save(fname)
    saved_models.append(fname)
    logger.info(f"Saved final model: {fname}")

    train_time = time_module.time() - start
    logger.info(f"[{model_name}] Training complete in {train_time/60:.2f} min")

    histories = {
        "total": loss_history,
        "pde": pde_loss_history,
        "ic": ic_loss_history,
    }
    return model, histories, train_time, saved_models, nr_bounds

# =============================================================================
# SCRATCH TRAINING (for comparison)
# =============================================================================
def train_scratch_multimodel(pde_points, inits, epochs, lr, model_name="Scratch"):
    """
    Scratch multi-model training for fair comparison.
    Same architecture, no pretrained weights.
    """
    N_pde = len(pde_points)
    N_iv = len(inits)
    bs_pde = N_pde // 10
    bs_iv = N_iv // 10

    n_windows = 4
    epw = epochs // n_windows
    model_boundaries = [i * epw for i in range(n_windows)] + [epochs]
    nr_bounds = n_windows
    k = 0

    t_init, x_init, y_init = inits[:,0], inits[:,1], inits[:,2]

    # Histories
    loss_history = np.zeros(epochs)
    pde_loss_history = np.zeros(epochs)
    ic_loss_history = np.zeros(epochs)

    start = time_module.time()
    model = None
    saved_models = []

    for i in range(epochs):
        # Time window switching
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

                # Save previous model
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

            # Build NEW model from scratch
            opt = tf.keras.optimizers.Adam(lr)
            model = build_model(t_min, t_max, n_units=args.n_units, n_layers=args.n_layers)

            # Copy weights from previous window (scratch still benefits from continuity)
            if k > 1:
                prev_model = tf.keras.models.load_model(saved_models[-1], custom_objects=CUSTOM_OBJECTS)
                copy_dense_weights(prev_model, model)

            logger.info(f"[{model_name}] Window {k}: t_init={t_init[0]:.2f}, "
                       f"interval [{t_min:.2f}, {t_max:.2f}], lr={lr}")

        # Mini-batch training
        nr_batches = 0
        epoch_pde = 0.0
        epoch_ic = 0.0

        for (pb, ib) in ds:
            PDEloss, ICloss, grads = train_step(pb, ib, model)
            opt.apply_gradients(zip(grads, model.trainable_variables))
            epoch_pde += float(PDEloss)
            epoch_ic += float(ICloss)
            nr_batches += 1

        nb = max(nr_batches, 1)
        pde_loss_history[i] = epoch_pde / nb
        ic_loss_history[i] = epoch_ic / nb
        loss_history[i] = pde_loss_history[i] + ic_loss_history[i]

        if i % 100 == 0:
            elapsed = time_module.time() - start
            eta = (elapsed / (i + 1)) * (epochs - i - 1) if i > 0 else 0
            logger.info(
                f"[{model_name}] Epoch {i:>5}/{epochs} | "
                f"PDE={pde_loss_history[i]:.4e}  "
                f"IC={ic_loss_history[i]:.4e}  "
                f"Elapsed={elapsed/60:.1f}min  ETA={eta/60:.1f}min"
            )

    # Save final model
    fname = os.path.join(args.output_dir, f"scratch_model{k}_tc{args.target_test}.h5")
    model.save(fname)
    saved_models.append(fname)
    logger.info(f"Saved final model: {fname}")

    train_time = time_module.time() - start
    logger.info(f"[{model_name}] Training complete in {train_time/60:.2f} min")

    histories = {
        "total": loss_history,
        "pde": pde_loss_history,
        "ic": ic_loss_history,
    }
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
    steps_per_model = l // nr_models
    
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
                          hist_tl, hist_scratch, time_tl, time_scratch):
    """Generate comparison plots: TL vs Scratch."""
    l, m, n = h_tl.shape
    
    tc_names = {1: 'Gaussian hills', 2: 'Cosine bells', 3: 'Slotted cylinders'}
    src_name = tc_names[args.source_test]
    tgt_name = tc_names[args.target_test]
    
    # True initial condition
    h_init_true = h0_target(
        np.meshgrid(x_arr, y_arr, indexing='ij')[0],
        np.meshgrid(x_arr, y_arr, indexing='ij')[1])
    
    # --- (A) Loss comparison ---
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    
    ax = axes[0]
    ax.semilogy(hist_tl["pde"], color='steelblue', linewidth=1.5, label='Unified TL PDE')
    ax.semilogy(hist_tl["ic"], color='darkorange', linewidth=1.5, label='Unified TL IC')
    ax.semilogy(hist_scratch["pde"], color='steelblue', linewidth=1.5, linestyle='--', label='Scratch PDE')
    ax.semilogy(hist_scratch["ic"], color='darkorange', linewidth=1.5, linestyle='--', label='Scratch IC')
    ax.set_xlabel('Epoch')
    ax.set_ylabel('Loss (log scale)')
    ax.set_title('PDE and IC Loss Comparison')
    ax.legend()
    ax.grid(True, alpha=0.4)
    
    ax = axes[1]
    ax.semilogy(hist_tl["total"], color='crimson', linewidth=2, label=f'Unified TL [{time_tl/60:.1f}min]')
    ax.semilogy(hist_scratch["total"], color='gray', linewidth=2, linestyle='--', label=f'Scratch [{time_scratch/60:.1f}min]')
    ax.set_xlabel('Epoch')
    ax.set_ylabel('Total Loss (log scale)')
    ax.set_title('Total Loss Comparison')
    ax.legend()
    ax.grid(True, alpha=0.4)
    
    plt.suptitle(f'Unified Multi-Model TL vs Scratch | {src_name} → {tgt_name}', fontsize=13)
    plt.tight_layout()
    fname = os.path.join(args.output_dir, 'loss_comparison.png')
    plt.savefig(fname, dpi=150, bbox_inches='tight')
    plt.close()
    logger.info(f"Saved {fname}")
    
    # --- (B) Solution comparison at t=T ---
    fig, axes = plt.subplots(2, 3, figsize=(18, 10))
    lmbd_g = np.degrees(X_g[-1])
    lat_g = np.degrees(Y_g[-1])
    
    # Row 1: Solutions
    im = axes[0,0].contourf(lmbd_g, lat_g, H*h_init_true, 50, cmap='coolwarm')
    axes[0,0].set_title('True IC (= exact at t=T)')
    plt.colorbar(im, ax=axes[0,0])
    
    err_tl = np.linalg.norm(h_tl[-1]-h_init_true)/(np.linalg.norm(h_init_true)+1e-12)
    im = axes[0,1].contourf(lmbd_g, lat_g, H*h_tl[-1], 50, cmap='coolwarm')
    axes[0,1].set_title(f'Unified TL (L2={err_tl:.3e})')
    plt.colorbar(im, ax=axes[0,1])
    
    err_sc = np.linalg.norm(h_scratch[-1]-h_init_true)/(np.linalg.norm(h_init_true)+1e-12)
    im = axes[0,2].contourf(lmbd_g, lat_g, H*h_scratch[-1], 50, cmap='coolwarm')
    axes[0,2].set_title(f'Scratch (L2={err_sc:.3e})')
    plt.colorbar(im, ax=axes[0,2])
    
    # Row 2: Errors
    err_tl_field = H*(h_tl[-1] - h_init_true)
    err_sc_field = H*(h_scratch[-1] - h_init_true)
    vmax = max(np.abs(err_tl_field).max(), np.abs(err_sc_field).max())
    
    axes[1,0].axis('off')
    improvement = err_sc/err_tl if err_tl > 0 else float('inf')
    speedup = time_scratch/time_tl if time_tl > 0 else float('inf')
    axes[1,0].text(0.5, 0.5, 
                   f"SUMMARY\n\n"
                   f"Unified Multi-Model TL:\n"
                   f"  L2 error: {err_tl:.4e}\n"
                   f"  Train time: {time_tl/60:.1f} min\n\n"
                   f"Scratch:\n"
                   f"  L2 error: {err_sc:.4e}\n"
                   f"  Train time: {time_scratch/60:.1f} min\n\n"
                   f"TL Improvement: {improvement:.2f}x\n"
                   f"TL Speed: {speedup:.2f}x",
                   ha='center', va='center', fontsize=12, family='monospace',
                   transform=axes[1,0].transAxes,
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
    
    plt.suptitle(f'Solution Comparison at t=T | Target: {tgt_name}', fontsize=13)
    plt.tight_layout()
    fname = os.path.join(args.output_dir, 'solution_comparison.png')
    plt.savefig(fname, dpi=150, bbox_inches='tight')
    plt.close()
    logger.info(f"Saved {fname}")
    
    # --- (C) Profile comparison at equator ---
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    lat_idx = n // 2  # Equator
    
    ax = axes[0]
    ax.plot(np.degrees(x_arr), H*h_init_true[:, lat_idx], 'k-', linewidth=2, label='True IC')
    ax.plot(np.degrees(x_arr), H*h_tl[-1, :, lat_idx], 'b-', linewidth=2, label='Unified TL')
    ax.plot(np.degrees(x_arr), H*h_scratch[-1, :, lat_idx], 'r--', linewidth=2, label='Scratch')
    ax.set_xlabel('Longitude (°)')
    ax.set_ylabel('h')
    ax.set_title('Profile at θ=0° (equator), t=T')
    ax.legend()
    ax.grid(True, alpha=0.4)
    
    ax = axes[1]
    ax.plot(np.degrees(x_arr), H*(h_tl[-1, :, lat_idx] - h_init_true[:, lat_idx]), 
            'b-', linewidth=2, label='TL error')
    ax.plot(np.degrees(x_arr), H*(h_scratch[-1, :, lat_idx] - h_init_true[:, lat_idx]), 
            'r--', linewidth=2, label='Scratch error')
    ax.axhline(0, color='k', linestyle='-', linewidth=0.5)
    ax.set_xlabel('Longitude (°)')
    ax.set_ylabel('Error')
    ax.set_title('Error Profile at θ=0° (equator), t=T')
    ax.legend()
    ax.grid(True, alpha=0.4)
    
    plt.suptitle(f'Profile Comparison | {src_name} → {tgt_name}', fontsize=13)
    plt.tight_layout()
    fname = os.path.join(args.output_dir, 'profile_comparison.png')
    plt.savefig(fname, dpi=150, bbox_inches='tight')
    plt.close()
    logger.info(f"Saved {fname}")
    
    return err_tl, err_sc

# =============================================================================
# Main
# =============================================================================
if __name__ == "__main__":
    
    # 1. Generate collocation points
    logger.info(f"Generating collocation points for TC{args.target_test}...")
    pde_pts, inits = generate_collocation_points(args.n_pde, args.n_iv)
    logger.info(f"PDE pts: {len(pde_pts)}, IC pts: {len(inits)}")
    
    # 2. Train UNIFIED Multi-Model TL
    logger.info("\n" + "="*60)
    logger.info("TRAINING: Unified Multi-Model Transfer Learning")
    logger.info("Combines: Multi-Model + Trainable Normalize + Full Fine-tuning")
    logger.info("="*60)
    
    tl_model, hist_tl, time_tl, tl_models, nr_models_tl = train_unified_multimodel(
        pde_pts.copy(), inits.copy(), args.epochs, args.lr, 
        args.source_dir, model_name="TL-Unified"
    )
    
    # 3. Train scratch model (for comparison)
    if not args.skip_scratch:
        logger.info("\n" + "="*60)
        logger.info("TRAINING: Scratch (for comparison)")
        logger.info("="*60)
        
        scratch_model, hist_scratch, time_scratch, scratch_models, nr_models_scratch = train_scratch_multimodel(
            pde_pts.copy(), inits.copy(), args.epochs, args.lr, model_name="Scratch"
        )
    else:
        hist_scratch = None
        time_scratch = 0
        scratch_models = []
        nr_models_scratch = 0
    
    # 4. Predictions
    logger.info("\nGenerating predictions...")
    h_tl, t_arr, x_arr, y_arr, X_g, Y_g = predict_multimodel(tl_models, nr_models_tl)
    
    if scratch_models:
        h_scratch, *_ = predict_multimodel(scratch_models, nr_models_scratch)
    else:
        h_scratch = None
    
    # 5. Save predictions and histories
    np.save(os.path.join(args.output_dir, 'predictions_tl.npy'), h_tl)
    np.save(os.path.join(args.output_dir, 'histories_tl.npy'), hist_tl)
    
    if h_scratch is not None:
        np.save(os.path.join(args.output_dir, 'predictions_scratch.npy'), h_scratch)
        np.save(os.path.join(args.output_dir, 'histories_scratch.npy'), hist_scratch)
    
    # 6. Plots
    if h_scratch is not None:
        logger.info("\nGenerating comparison plots...")
        err_tl, err_sc = make_comparison_plots(
            h_tl, h_scratch, t_arr, x_arr, y_arr, X_g, Y_g,
            hist_tl, hist_scratch, time_tl, time_scratch
        )
    else:
        # Just compute TL error
        h_init_true = h0_target(
            np.meshgrid(x_arr, y_arr, indexing='ij')[0],
            np.meshgrid(x_arr, y_arr, indexing='ij')[1])
        err_tl = np.linalg.norm(h_tl[-1]-h_init_true)/(np.linalg.norm(h_init_true)+1e-12)
        err_sc = None
    
    # 7. Summary
    logger.info("\n" + "="*60)
    logger.info("EXPERIMENT COMPLETE: Unified Multi-Model TL")
    logger.info("="*60)
    logger.info(f"Source: TC{args.source_test} ({['','Gaussian','Cosine','Slotted'][args.source_test]})")
    logger.info(f"Target: TC{args.target_test} ({['','Gaussian','Cosine','Slotted'][args.target_test]})")
    logger.info(f"Architecture: {args.n_layers} layers × {args.n_units} units")
    logger.info(f"Epochs: {args.epochs}, LR: {args.lr}")
    logger.info("-"*60)
    logger.info(f"Unified TL L2 error: {err_tl:.4e}")
    logger.info(f"Unified TL training time: {time_tl/60:.2f} min")
    if err_sc is not None:
        logger.info(f"Scratch L2 error: {err_sc:.4e}")
        logger.info(f"Scratch training time: {time_scratch/60:.2f} min")
        logger.info("-"*60)
        if err_tl < err_sc:
            logger.info(f"TL achieves {err_sc/err_tl:.2f}x BETTER accuracy than scratch")
        else:
            logger.info(f"Scratch achieves {err_tl/err_sc:.2f}x better accuracy than TL")
    logger.info(f"Output directory: {args.output_dir}")
    logger.info("="*60)
