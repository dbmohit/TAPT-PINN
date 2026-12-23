"""
PINN for Linear Advection on Sphere with Deformational Wind Field
==================================================================
Solves: ∂h/∂t + u/(cos θ) * ∂h/∂λ + v * ∂h/∂θ = 0

Wind field from Lauritzen et al. (Eqs. 18-20):
  u(λ,θ,t) = (10R/T)sin²(λ')sin(2θ)cos(πt/T) + (2πR/T)cos(θ)
  v(λ,θ,t) = (10R/T)sin(2λ')cos(θ)cos(πt/T)
  where λ' = λ - 2πt/T

Test cases:
  1 - Gaussian hills (smooth)
  2 - Cosine bells (quasi-smooth)
  3 - Slotted cylinders (discontinuous)

HPC Usage:
  python pinn_deformational_hpc.py --test_case 1 --epochs 18000 --output_dir ./results
  
SLURM Example:
  sbatch --job-name=pinn_tc1 --output=pinn_%j.log run_pinn.sh 1 18000
"""

import tensorflow as tf
import numpy as np
from pyDOE import lhs
import matplotlib
matplotlib.use('Agg')  # Non-interactive backend for HPC
import matplotlib.pyplot as plt
import os
import sys
import argparse
import time as time_module
import logging
from datetime import datetime

# Set float64 precision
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
# Parse command line arguments
# =============================================================================
parser = argparse.ArgumentParser(description='PINN for Linear Advection on Sphere')
parser.add_argument('--test_case', type=int, default=1, choices=[1, 2, 3],
                    help='Test case: 1=Gaussian hills, 2=Cosine bells, 3=Slotted cylinders')
parser.add_argument('--epochs', type=int, default=18000,
                    help='Total number of training epochs')
parser.add_argument('--output_dir', type=str, default='./results',
                    help='Output directory for results')
parser.add_argument('--n_pde', type=int, default=200000,
                    help='Number of PDE collocation points')
parser.add_argument('--n_iv', type=int, default=20000,
                    help='Number of initial value points')
parser.add_argument('--n_units', type=int, default=64,
                    help='Number of units per hidden layer')
parser.add_argument('--n_layers', type=int, default=6,
                    help='Number of hidden layers')
parser.add_argument('--checkpoint_freq', type=int, default=1000,
                    help='Checkpoint frequency (epochs)')
parser.add_argument('--skip_numerical', action='store_true',
                    help='Skip numerical comparison (faster)')
parser.add_argument('--seed', type=int, default=42,
                    help='Random seed for reproducibility')

# Support both --arg and positional for backward compatibility
args, unknown = parser.parse_known_args()

# Backward compatibility: allow positional arguments
if len(unknown) >= 1 and unknown[0].isdigit():
    args.test_case = int(unknown[0])
if len(unknown) >= 2 and unknown[1].isdigit():
    args.epochs = int(unknown[1])

test_case = args.test_case
epochs = args.epochs
output_dir = args.output_dir
N_pde = args.n_pde
N_iv = args.n_iv
n_units = args.n_units
n_layers = args.n_layers
checkpoint_freq = args.checkpoint_freq
skip_numerical = args.skip_numerical

# Set random seeds for reproducibility
np.random.seed(args.seed)
tf.random.set_seed(args.seed)

# Create output directory
os.makedirs(output_dir, exist_ok=True)

# Setup logging
log_file = os.path.join(output_dir, f'pinn_test{test_case}_{datetime.now().strftime("%Y%m%d_%H%M%S")}.log')
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler(log_file),
        logging.StreamHandler(sys.stdout)
    ]
)
logger = logging.getLogger(__name__)

logger.info(f"Starting PINN training")
logger.info(f"Test case: {test_case}, Epochs: {epochs}")
logger.info(f"Output directory: {output_dir}")
logger.info(f"N_pde: {N_pde}, N_iv: {N_iv}")
logger.info(f"Network: {n_layers} layers x {n_units} units")

# =============================================================================
# Problem parameters
# =============================================================================
T = 86400  # Time scale
U = 1      # Velocity scale
H = 1000   # Height scale

# Common parameters for all test cases
days = 5  # T = 5 in non-dimensional units  
R_flow = 1.0  # Normalized sphere radius
T_period = days
R_sphere = 1.0

# =============================================================================
# Initial conditions and velocity field based on test case
# =============================================================================

# Time-dependent velocity field (Lauritzen et al., Eqs. 18-20)
# Same for all test cases
def u0(lmbd, tht, t=0):
    lmbd_prime = lmbd - 2*np.pi*t/T_period
    term1 = (10*R_flow/T_period) * tf.sin(lmbd_prime)**2 * tf.sin(2*tht) * tf.cos(np.pi*t/T_period)
    term2 = (2*np.pi*R_flow/T_period) * tf.cos(tht)
    return (term1 + term2) / U

def v0(lmbd, tht, t=0):
    lmbd_prime = lmbd - 2*np.pi*t/T_period
    return (10*R_flow/T_period) * tf.sin(2*lmbd_prime) * tf.cos(tht) * tf.cos(np.pi*t/T_period) / U

# Common centers for all test cases
lmbd1, tht1 = 5*np.pi/6, 0.0
lmbd2, tht2 = 7*np.pi/6, 0.0

def great_circle_distance(lmbd, tht, lmbd_c, tht_c):
    return R_sphere * np.arccos(
        np.clip(np.sin(tht_c) * np.sin(tht) + 
        np.cos(tht_c) * np.cos(tht) * np.cos(lmbd - lmbd_c), -1, 1)
    )

if test_case == 1:  # Gaussian hills
    
    # Gaussian parameters
    hmax = 0.95 * 1000.0
    b = 5.0
    
    # Cartesian centers
    X1 = R_sphere * np.cos(tht1) * np.cos(lmbd1)
    Y1 = R_sphere * np.cos(tht1) * np.sin(lmbd1)
    Z1 = R_sphere * np.sin(tht1)
    X2 = R_sphere * np.cos(tht2) * np.cos(lmbd2)
    Y2 = R_sphere * np.cos(tht2) * np.sin(lmbd2)
    Z2 = R_sphere * np.sin(tht2)
    
    def h1(lmbd, tht):
        X = R_sphere * np.cos(tht) * np.cos(lmbd)
        Y = R_sphere * np.cos(tht) * np.sin(lmbd)
        Z = R_sphere * np.sin(tht)
        return hmax * np.exp(-b * ((X - X1)**2 + (Y - Y1)**2 + (Z - Z1)**2))
    
    def h2(lmbd, tht):
        X = R_sphere * np.cos(tht) * np.cos(lmbd)
        Y = R_sphere * np.cos(tht) * np.sin(lmbd)
        Z = R_sphere * np.sin(tht)
        return hmax * np.exp(-b * ((X - X2)**2 + (Y - Y2)**2 + (Z - Z2)**2))
    
    h0 = lambda lmbd, tht: (h1(lmbd, tht) + h2(lmbd, tht)) / H
    
elif test_case == 2:  # Cosine bells
    
    hmax = 1.0 * 1000.0
    r_base = 0.5
    b_background = 0.1 * 1000.0
    c_amplitude = 0.9 * 1000.0
    
    def h0(lmbd, tht):
        r1 = great_circle_distance(lmbd, tht, lmbd1, tht1)
        r2 = great_circle_distance(lmbd, tht, lmbd2, tht2)
        bell1 = np.where(r1 < r_base, (hmax / 2.0) * (1 + np.cos(np.pi * r1 / r_base)), 0.0)
        bell2 = np.where(r2 < r_base, (hmax / 2.0) * (1 + np.cos(np.pi * r2 / r_base)), 0.0)
        return (b_background + c_amplitude * (bell1 + bell2) / hmax) / H

elif test_case == 3:  # Slotted cylinders
    
    r_base = 0.5
    b_background = 0.1 * 1000.0
    c_amplitude = 1.0 * 1000.0
    slot_width = r_base / (6 * R_sphere)
    slot_depth = (5/12) * r_base / R_sphere
    
    def periodic_lon_diff(lmbd, lmbd_c):
        diff = lmbd - lmbd_c
        return np.mod(diff + np.pi, 2*np.pi) - np.pi
    
    def h0(lmbd, tht):
        r1 = great_circle_distance(lmbd, tht, lmbd1, tht1)
        r2 = great_circle_distance(lmbd, tht, lmbd2, tht2)
        
        lmbd = np.asarray(lmbd)
        tht = np.asarray(tht)
        r1 = np.asarray(r1)
        r2 = np.asarray(r2)
        
        result = np.full_like(lmbd, b_background, dtype=np.float64)
        
        in_cyl1 = r1 <= r_base
        lon_diff1 = periodic_lon_diff(lmbd, lmbd1)
        in_slot1 = np.abs(lon_diff1) < slot_width
        slot1_open = (tht - tht1) < -slot_depth
        cyl1_filled = in_cyl1 & (~in_slot1 | (in_slot1 & slot1_open))
        
        in_cyl2 = r2 <= r_base
        lon_diff2 = periodic_lon_diff(lmbd, lmbd2)
        in_slot2 = np.abs(lon_diff2) < slot_width
        slot2_open = (tht - tht2) > slot_depth
        cyl2_filled = in_cyl2 & (~in_slot2 | (in_slot2 & slot2_open))
        
        result = np.where(cyl1_filled | cyl2_filled, c_amplitude, result)
        return result / H

else:
    raise ValueError(f"Unknown test_case: {test_case}. Use 1, 2, or 3.")

# =============================================================================
# Domain boundaries
# =============================================================================
lmbdleft, lmbdright = -np.pi, np.pi
thtlower, thtupper = -np.pi/2, np.pi/2
t0, tfinal = 0, days

logger.info(f"Domain: lambda in [{lmbdleft:.4f}, {lmbdright:.4f}], theta in [{thtlower:.4f}, {thtupper:.4f}]")
logger.info(f"Time: t in [{t0}, {tfinal}]")

# =============================================================================
# Custom Keras Layers
# =============================================================================
class PeriodicSphere(tf.keras.layers.Layer):
    def __init__(self, name=None, **kwargs):
        super(PeriodicSphere, self).__init__(name=name)
        super(PeriodicSphere, self).__init__(**kwargs)

    def call(self, inputs):
        return tf.concat((tf.cos(inputs[1])*tf.cos(inputs[0]),
                   tf.cos(inputs[1])*tf.sin(inputs[0]),
                   tf.sin(inputs[1])), axis=1)


class Normalize(tf.keras.layers.Layer):
    def __init__(self, xmin, xmax, name=None, **kwargs):
        super(Normalize, self).__init__(name=name)
        self.xmin = xmin
        self.xmax = xmax
        super(Normalize, self).__init__(**kwargs)

    def call(self, inputs):
        return 2.0*(inputs-self.xmin)/(self.xmax-self.xmin)-1.0

    def get_config(self):
        config = super(Normalize, self).get_config()
        config.update({'xmin': self.xmin, 'xmax': self.xmax})
        return config


class AdaptiveActivation(tf.keras.layers.Layer):
    def __init__(self, name=None, **kwargs):
        super(AdaptiveActivation, self).__init__(name=name)
        init = tf.keras.initializers.ones()
        self.a = tf.Variable(initial_value=init(shape=(1,)), dtype=tf.float64, trainable=True)
        super(AdaptiveActivation, self).__init__(**kwargs)

    def call(self, inputs):
        return tf.math.tanh(self.a*inputs)

# =============================================================================
# Model definition
# =============================================================================
def build_model(t0, tfinal, n_units=20, n_layers=4, summary=False):
    inp1 = tf.keras.layers.Input(shape=(1,))
    b1 = Normalize(t0, tfinal)(inp1)

    inp2 = tf.keras.layers.Input(shape=(1,))
    inp3 = tf.keras.layers.Input(shape=(1,))
    b23 = PeriodicSphere()([inp2, inp3])

    b = tf.keras.layers.Concatenate()([b1, b23])

    for i in range(n_layers):
        b = tf.keras.layers.Dense(n_units, 'tanh', kernel_initializer='glorot_normal')(b)
    out = tf.keras.layers.Dense(1, activation='linear', use_bias=False)(b)

    model = tf.keras.models.Model([inp1, inp2, inp3], out)
    
    if summary:
        model.summary()

    return model

# =============================================================================
# Collocation points generation
# =============================================================================
def defineCollocationPoints(t_bdry, x_bdry, y_bdry, N_pde=50000, N_iv=10000):
    t_bdry, x_bdry, y_bdry = np.array(t_bdry), np.array(x_bdry), np.array(y_bdry)
    
    txy_min = np.array([t_bdry[0], x_bdry[0], 0])
    txy_max = np.array([t_bdry[1], x_bdry[1], 1])  
    pde_points = txy_min + (txy_max - txy_min)*lhs(3, N_pde)
    t_pde = pde_points[:, 0]
    x_pde = pde_points[:, 1]
    y_pde = np.arccos(1-2*pde_points[:, 2]) + y_bdry[0]
    
    pdes = np.column_stack([t_pde, x_pde, y_pde]).astype(np.float64)
    pdes = pdes[np.argsort(pdes[:,0])]  

    init_points = txy_min[1:] + (txy_max[1:] - txy_min[1:])*lhs(2, N_iv)
    x_init = init_points[:, 0]
    y_init = np.arccos(1-2*init_points[:, 1]) + y_bdry[0]
    t_init = t_bdry[0]+0*x_init

    inits = np.column_stack([t_init, x_init, y_init]).astype(np.float64)

    return (pdes, inits)

# =============================================================================
# Training function
# =============================================================================
@tf.function
def train_network(pdes, inits, u0, v0, model):
    t_pde, x_pde, y_pde = pdes[:,:1], pdes[:,1:2], pdes[:,2:3]
    t_init, x_init, y_init = inits[:,:1], inits[:,1:2], inits[:,2:3]
    h_init = inits[:,3:4]

    with tf.GradientTape(persistent=True) as tape:
        with tf.GradientTape() as tape2:
            tape2.watch(t_pde), tape2.watch(x_pde), tape2.watch(y_pde)
            h = model([t_pde, x_pde, y_pde], training=True)  
        [dhdt, dhdx, dhdy] = tape2.gradient(h, [t_pde, x_pde, y_pde])

        # Linear advection equation with time-dependent velocity
        eqn = dhdt + u0(x_pde,y_pde,t_pde)/tf.cos(y_pde)*dhdx + v0(x_pde,y_pde,t_pde)*dhdy

        PDEloss = tf.reduce_mean(tf.square(eqn))
        h_init_pred = model([t_init, x_init, y_init], training=True)
        ICloss = tf.reduce_mean(tf.square(h_init-h_init_pred))

    gradPDE = tape.gradient(PDEloss, model.trainable_variables)
    gradIVP = tape.gradient(ICloss, model.trainable_variables)
    gradPDE_f = tf.concat([tf.reshape(p, [-1]) for p in gradPDE], axis=0)
    gradIVP_f = tf.concat([tf.reshape(p, [-1]) for p in gradIVP], axis=0)

    # Project conflicting gradients
    if tf.reduce_sum(tf.multiply(gradIVP_f, gradPDE_f)) < 0:
        if tf.random.uniform([1]) < 0.5:
            proj = tf.reduce_sum(tf.multiply(gradPDE_f, gradIVP_f))/tf.reduce_sum(tf.square(gradIVP_f))
            gradPDE = [gPDE - proj*gIVP for gPDE, gIVP in zip(gradPDE, gradIVP)]
        else:
            proj = tf.reduce_sum(tf.multiply(gradPDE_f, gradIVP_f))/tf.reduce_sum(tf.square(gradPDE_f))
            gradIVP = [gIVP - proj*gPDE for gPDE, gIVP in zip(gradPDE, gradIVP)]

    grads = [gPDE+gIVP for gPDE, gIVP in zip(gradPDE, gradIVP)]

    return PDEloss, ICloss, grads

# =============================================================================
# Main PINN training loop
# =============================================================================
def PINNtrain(pde_points, inits, u0, v0, epochs=10000, output_dir='./results'):
    N_pde, N_iv = len(pde_points), len(inits)
    bs_pdes, bs_inits = N_pde//10, N_iv//10

    # Split training into 4 time windows
    n_windows = 4
    epochs_per_window = epochs // n_windows
    model_boundaries = [i * epochs_per_window for i in range(n_windows)] + [epochs]
    
    lr_model = [1e-3 for i in range(100)]
    logger.info(f"Model boundaries: {model_boundaries}")
    logger.info(f"Number of time windows: {len(model_boundaries)-1}")

    nr_boundaries = len(model_boundaries)-1
    k = 0

    t_init, x_init, y_init = inits[:,0], inits[:,1], inits[:,2]

    epoch_loss = np.zeros(epochs)
    nr_batches = 0
    start_time = time_module.time()

    for i in range(epochs): # Loop over epochs
        if np.mod(i, model_boundaries[k]) == 0:# Check if we need to switch to the next model
            k += 1

            if k == 1:
                h_init_vals = h0(x_init, y_init)
            else:
                t_init = (k-1)*tfinal/nr_boundaries + 0*t_init
                h_init_vals = model([np.expand_dims(t_init, axis=1), 
                         np.expand_dims(x_init, axis=1), 
                         np.expand_dims(y_init, axis=1)])[:,0]  

                fname = os.path.join(output_dir, f"model{k-1}_test{test_case}.h5")
                model.save(fname)
                logger.info(f"Saved {fname}")

            inits = np.column_stack([t_init, x_init, y_init, h_init_vals])

            ds_init = tf.data.Dataset.from_tensor_slices(inits)
            ds_init = ds_init.cache().shuffle(N_iv).batch(bs_inits)
      
            N_ds = k*N_pde//nr_boundaries
            N_ds_ = (k-1)*N_pde//nr_boundaries
            pts = pde_points[N_ds_:N_ds]
            t_min, t_max = pts[:,0].min(), pts[:,0].max()

            ds_pde = tf.data.Dataset.from_tensor_slices(pde_points[N_ds_:N_ds])
            ds_pde = ds_pde.cache().shuffle(N_ds-N_ds_).batch(bs_pdes)
            ds = tf.data.Dataset.zip((ds_pde, ds_init))
            ds = ds.prefetch(tf.data.experimental.AUTOTUNE)

            opt = tf.keras.optimizers.Adam(lr_model[k-1])
            model = build_model(t_min, t_max, n_units=n_units, n_layers=n_layers) 

            if k > 1:
                logger.info("Copying weights from previous model...")
                fname = os.path.join(output_dir, f"model{k-1}_test{test_case}.h5")
                model_ = tf.keras.models.load_model(fname, custom_objects={
                    'Normalize': Normalize, 
                    'PeriodicSphere': PeriodicSphere,
                    'AdaptiveActivation': AdaptiveActivation
                })
                model.set_weights(model_.get_weights())

            logger.info(f"Training model {k} for t_init={t_init[0]:.2f}, interval [{t_min:.2f}, {t_max:.2f}], lr={lr_model[k-1]}")

        for (pdes_batch, inits_batch) in ds:
            PDEloss, ICloss, grads = train_network(pdes_batch, inits_batch, u0, v0, model)
            opt.apply_gradients(zip(grads, model.trainable_variables))
            epoch_loss[i] += PDEloss + ICloss
            nr_batches += 1

        epoch_loss[i] /= nr_batches
        nr_batches = 0

        if np.mod(i, 100) == 0:
            elapsed = time_module.time() - start_time
            eta = (elapsed / (i + 1)) * (epochs - i - 1) if i > 0 else 0
            logger.info(f"Epoch {i}/{epochs}: PDE={PDEloss:.6f}, IC={ICloss:.6f}, Elapsed={elapsed/60:.1f}min, ETA={eta/60:.1f}min")
        
        # Checkpoint
        if np.mod(i, checkpoint_freq) == 0 and i > 0:
            ckpt_fname = os.path.join(output_dir, f"checkpoint_model{k}_epoch{i}_test{test_case}.h5")
            model.save(ckpt_fname)
            np.save(os.path.join(output_dir, f'checkpoint_loss_epoch{i}_test{test_case}.npy'), epoch_loss[:i+1])
            logger.info(f"Checkpoint saved at epoch {i}")

    fname = os.path.join(output_dir, f"model{k}_test{test_case}.h5")
    model.save(fname)
    logger.info(f"Saved final model: {fname}")
    
    total_time = time_module.time() - start_time
    logger.info(f"Total training time: {total_time/60:.2f} minutes")

    return epoch_loss, k

# =============================================================================
# Prediction function
# =============================================================================
def predict(nr_models, t, x, y, test_case, output_dir='./results'):
    total_steps = len(t)
    steps_per_model = total_steps // nr_models
    h = np.zeros((total_steps, 1))
    
    for i in range(nr_models):
        curr_model = os.path.join(output_dir, f"model{i+1}_test{test_case}.h5")
        model = tf.keras.models.load_model(curr_model, custom_objects={
            'Normalize': Normalize, 
            'PeriodicSphere': PeriodicSphere,
            'AdaptiveActivation': AdaptiveActivation
        })
        
        tt = tf.Variable(t[i*steps_per_model:(i+1)*steps_per_model,])
        xx = tf.Variable(x[i*steps_per_model:(i+1)*steps_per_model,])
        yy = tf.Variable(y[i*steps_per_model:(i+1)*steps_per_model,])

        hh = model([tt, xx, yy])
        h[i*steps_per_model:(i+1)*steps_per_model,:] = hh
        
    return h

# =============================================================================
# Main execution
# =============================================================================
if __name__ == "__main__":
    logger.info("="*60)
    logger.info(f"PINN Linear Advection on Sphere - Deformational Wind Field")
    logger.info(f"Test case: {test_case}, Epochs: {epochs}")
    logger.info("="*60)
    
    # Generate collocation points
    logger.info(f"Generating {N_pde} PDE points and {N_iv} initial condition points...")
    (pdes, inits) = defineCollocationPoints([t0, tfinal], [lmbdleft, lmbdright], [thtlower, thtupper], N_pde, N_iv)
    
    # Train PINN
    logger.info("Starting training...")
    loss, nr_models = PINNtrain(pdes, inits, u0, v0, epochs, output_dir)
    
    # Save loss history
    np.save(os.path.join(output_dir, f'loss_test{test_case}_epochs{epochs}.npy'), loss)
    
    # Plot loss
    plt.figure(figsize=(10, 6))
    plt.semilogy(range(epochs), loss)
    plt.xlabel('Epochs')
    plt.ylabel('Loss')
    plt.title(f'Training Loss - Test Case {test_case}')
    plt.grid(True)
    plt.savefig(os.path.join(output_dir, f'loss_test{test_case}_epochs{epochs}.png'), dpi=150)
    plt.close()
    
    # Generate predictions and visualizations
    logger.info("Generating predictions...")
    l, m, n = days+1, 150, 75
    t = np.linspace(t0, tfinal, l)
    x = np.linspace(lmbdleft, lmbdright, m)
    y = np.linspace(thtlower, thtupper, n)
    T_p, X_p, Y_p = np.meshgrid(t, x, y, indexing='ij')

    tt = np.expand_dims(T_p.flatten(), axis=1)
    xx = np.expand_dims(X_p.flatten(), axis=1)
    yy = np.expand_dims(Y_p.flatten(), axis=1)

    h = predict(nr_models, tt, xx, yy, test_case, output_dir)
    h = np.reshape(h, (l, m, n))
    
    # Save predictions
    np.save(os.path.join(output_dir, f'predictions_test{test_case}_epochs{epochs}.npy'), h)
    
    # Plot results at different times
    fig, axes = plt.subplots(2, 3, figsize=(18, 10))
    time_indices = [0, l//4, l//2, 3*l//4, l-1]
    
    for idx, t_idx in enumerate(time_indices):
        ax = axes.flatten()[idx]
        im = ax.contourf(np.degrees(X_p[t_idx,]), np.degrees(Y_p[t_idx,]), H*h[t_idx,:,:], 
                         100, cmap=plt.cm.coolwarm)
        ax.set_xlabel('Longitude (degrees)')
        ax.set_ylabel('Latitude (degrees)')
        ax.set_title(f't = {t[t_idx]:.2f}')
        plt.colorbar(im, ax=ax)
    
    # Difference plot
    ax = axes.flatten()[5]
    diff = H * (h[-1,:,:] - h[0,:,:])
    im = ax.contourf(np.degrees(X_p[0,]), np.degrees(Y_p[0,]), diff, 100, cmap=plt.cm.coolwarm)
    ax.set_xlabel('Longitude (degrees)')
    ax.set_ylabel('Latitude (degrees)')
    ax.set_title(f'h(T) - h(0), Max error = {np.abs(diff).max():.2f}')
    plt.colorbar(im, ax=ax)
    
    plt.tight_layout()
    plt.suptitle(f'PINN Solution - Test Case {test_case} ({epochs} epochs)', fontsize=14, y=1.02)
    plt.savefig(os.path.join(output_dir, f'results_test{test_case}_epochs{epochs}.png'), dpi=150, bbox_inches='tight')
    plt.close()
    
    # ==========================================================================
    # Profile Plots (cross-section at equator θ=0)
    # ==========================================================================
    logger.info("Generating profile plots...")
    lat_idx = n // 2  # Equator index
    
    fig, axes = plt.subplots(2, 3, figsize=(18, 10))
    
    # Initial condition profile
    h_init_profile = h0(x, y[lat_idx] * np.ones_like(x))
    
    for idx, t_idx in enumerate(time_indices):
        ax = axes.flatten()[idx]
        h_profile = H * h[t_idx, :, lat_idx]
        ax.plot(np.degrees(x), H * h_init_profile, 'k--', linewidth=2, label='Initial (t=0)')
        ax.plot(np.degrees(x), h_profile, 'b-', linewidth=2, label=f't={t[t_idx]:.2f}')
        ax.set_xlabel('Longitude (degrees)')
        ax.set_ylabel('h')
        ax.set_title(f'Profile at θ=0°, t={t[t_idx]:.2f}')
        ax.legend()
        ax.grid(True)
    
    # Final vs initial comparison
    ax = axes.flatten()[5]
    ax.plot(np.degrees(x), H * h_init_profile, 'k--', linewidth=2, label='Initial (t=0)')
    ax.plot(np.degrees(x), H * h[-1, :, lat_idx], 'r-', linewidth=2, label=f'Final (t={t[-1]:.2f})')
    ax.set_xlabel('Longitude (degrees)')
    ax.set_ylabel('h')
    ax.set_title(f'Initial vs Final Profile at θ=0°')
    ax.legend()
    ax.grid(True)
    
    plt.tight_layout()
    plt.suptitle(f'PINN Profile Plots - Test Case {test_case} ({epochs} epochs)', fontsize=14, y=1.02)
    plt.savefig(os.path.join(output_dir, f'profile_test{test_case}_epochs{epochs}.png'), dpi=150, bbox_inches='tight')
    plt.close()
    
    logger.info("="*60)
    logger.info("Training complete!")
    logger.info(f"Output directory: {output_dir}")
    logger.info(f"Models saved: model1_test{test_case}.h5 to model{nr_models}_test{test_case}.h5")
    logger.info(f"Loss plot: loss_test{test_case}_epochs{epochs}.png")
    logger.info(f"Results plot: results_test{test_case}_epochs{epochs}.png")
    logger.info(f"Profile plot: profile_test{test_case}_epochs{epochs}.png")
    logger.info(f"Predictions: predictions_test{test_case}_epochs{epochs}.npy")
    logger.info("="*60)
    
    # ==========================================================================
    # NUMERICAL COMPARISON (separate section)
    # ==========================================================================
    if skip_numerical:
        logger.info("Skipping numerical comparison (--skip_numerical flag set)")
        sys.exit(0)  # GPU_EDITS.md: make --skip_numerical actually skip the block below
    logger.info("="*60)
    logger.info("NUMERICAL COMPARISON")
    print("="*60)
    
    # NumPy versions of velocity for numerical solver
    def u0_np(lmbd, tht, t_val=0):
        lmbd_prime = lmbd - 2*np.pi*t_val/T_period
        term1 = (10*R_flow/T_period) * np.sin(lmbd_prime)**2 * np.sin(2*tht) * np.cos(np.pi*t_val/T_period)
        term2 = (2*np.pi*R_flow/T_period) * np.cos(tht)
        return (term1 + term2) / U
    
    def v0_np(lmbd, tht, t_val=0):
        lmbd_prime = lmbd - 2*np.pi*t_val/T_period
        return (10*R_flow/T_period) * np.sin(2*lmbd_prime) * np.cos(tht) * np.cos(np.pi*t_val/T_period) / U
    
    # NumPy version of initial condition
    def h0_np(lmbd, tht):
        return h0(lmbd, tht)
    
    # Semi-Lagrangian solver
    from scipy.interpolate import RegularGridInterpolator
    
    def semi_lagrangian_step(h_grid, lmbd, tht, u_func, v_func, t_curr, dt):
        """Single semi-Lagrangian time step."""
        m, n = len(lmbd), len(tht)
        LMB, THT = np.meshgrid(lmbd, tht, indexing='ij')
        
        # Get velocities at current time
        u = u_func(LMB, THT, t_curr) / np.cos(THT)
        v = v_func(LMB, THT, t_curr)
        
        # Departure points (backward trajectory)
        lmbd_dep = LMB - u * dt
        tht_dep = THT - v * dt
        
        # Periodic in longitude
        lmbd_dep = np.mod(lmbd_dep + np.pi, 2*np.pi) - np.pi
        # Clamp latitude
        tht_dep = np.clip(tht_dep, tht[0], tht[-1])
        
        # Interpolate
        interp = RegularGridInterpolator((lmbd, tht), h_grid, method='cubic', 
                                          bounds_error=False, fill_value=None)
        points = np.column_stack([lmbd_dep.ravel(), tht_dep.ravel()])
        h_new = interp(points).reshape(m, n)
        
        return h_new
    
    def semi_lagrangian_solve(h0_func, lmbd, tht, t_final, u_func, v_func, dt=0.01):
        """Solve advection using semi-Lagrangian scheme."""
        h = h0_func(np.meshgrid(lmbd, tht, indexing='ij')[0],
                    np.meshgrid(lmbd, tht, indexing='ij')[1])
        
        nt = int(np.ceil(t_final / dt))
        dt_actual = t_final / nt
        
        t_curr = 0
        for _ in range(nt):
            h = semi_lagrangian_step(h, lmbd, tht, u_func, v_func, t_curr, dt_actual)
            t_curr += dt_actual
        
        return h
    
    # Run numerical comparison
    print("Running Semi-Lagrangian solver...")
    import time as time_module
    
    m_num, n_num = 100, 50
    lmbd_num = np.linspace(-np.pi, np.pi, m_num, endpoint=False)
    tht_num = np.linspace(-np.pi/2, np.pi/2, n_num)
    
    t_start = time_module.time()
    h_numerical = semi_lagrangian_solve(h0_np, lmbd_num, tht_num, tfinal, u0_np, v0_np, dt=0.02)
    t_numerical = time_module.time() - t_start
    print(f"Semi-Lagrangian computation time: {t_numerical:.2f}s")
    
    # PINN prediction at same resolution
    print("PINN prediction at numerical resolution...")
    LMB_num, THT_num = np.meshgrid(lmbd_num, tht_num, indexing='ij')
    tt_num = np.full(LMB_num.size, tfinal).reshape(-1, 1)
    xx_num = LMB_num.flatten().reshape(-1, 1)
    yy_num = THT_num.flatten().reshape(-1, 1)
    
    # Load final model for comparison
    final_model = tf.keras.models.load_model(f"model{nr_models}_test{test_case}.h5", custom_objects={
        'Normalize': Normalize, 
        'PeriodicSphere': PeriodicSphere,
        'AdaptiveActivation': AdaptiveActivation
    })
    
    t_start = time_module.time()
    h_pinn_compare = final_model.predict([tt_num, xx_num, yy_num], batch_size=2048, verbose=0)[:, 0].reshape(m_num, n_num)
    t_pinn = time_module.time() - t_start
    print(f"PINN prediction time: {t_pinn:.2f}s")
    
    # Initial condition at same resolution
    h_init_num = h0_np(LMB_num, THT_num)
    
    # Compute errors (relative L2)
    err_numerical = np.linalg.norm(h_numerical - h_init_num) / (np.linalg.norm(h_init_num) + 1e-12)
    err_pinn = np.linalg.norm(h_pinn_compare - h_init_num) / (np.linalg.norm(h_init_num) + 1e-12)
    
    print(f"\nRelative L2 error (vs initial condition at t=T):")
    print(f"  Semi-Lagrangian: {err_numerical:.4e}")
    print(f"  PINN:            {err_pinn:.4e}")
    
    # Comparison plot: Numerical vs PINN at t=T
    fig, axes = plt.subplots(2, 3, figsize=(18, 10))
    
    # Initial condition
    ax = axes[0, 0]
    im = ax.contourf(np.degrees(LMB_num), np.degrees(THT_num), H * h_init_num, 50, cmap='coolwarm')
    ax.set_title('Initial Condition (t=0)')
    ax.set_xlabel('Longitude (deg)')
    ax.set_ylabel('Latitude (deg)')
    plt.colorbar(im, ax=ax)
    
    # Semi-Lagrangian solution
    ax = axes[0, 1]
    im = ax.contourf(np.degrees(LMB_num), np.degrees(THT_num), H * h_numerical, 50, cmap='coolwarm')
    ax.set_title(f'Semi-Lagrangian (t={tfinal})')
    ax.set_xlabel('Longitude (deg)')
    ax.set_ylabel('Latitude (deg)')
    plt.colorbar(im, ax=ax)
    
    # PINN solution
    ax = axes[0, 2]
    im = ax.contourf(np.degrees(LMB_num), np.degrees(THT_num), H * h_pinn_compare, 50, cmap='coolwarm')
    ax.set_title(f'PINN (t={tfinal})')
    ax.set_xlabel('Longitude (deg)')
    ax.set_ylabel('Latitude (deg)')
    plt.colorbar(im, ax=ax)
    
    # Numerical error
    ax = axes[1, 0]
    err_num_field = H * (h_numerical - h_init_num)
    im = ax.contourf(np.degrees(LMB_num), np.degrees(THT_num), err_num_field, 50, cmap='RdBu_r')
    ax.set_title(f'Semi-Lagrangian Error (L2={err_numerical:.2e})')
    ax.set_xlabel('Longitude (deg)')
    ax.set_ylabel('Latitude (deg)')
    plt.colorbar(im, ax=ax)
    
    # PINN error
    ax = axes[1, 1]
    err_pinn_field = H * (h_pinn_compare - h_init_num)
    im = ax.contourf(np.degrees(LMB_num), np.degrees(THT_num), err_pinn_field, 50, cmap='RdBu_r')
    ax.set_title(f'PINN Error (L2={err_pinn:.2e})')
    ax.set_xlabel('Longitude (deg)')
    ax.set_ylabel('Latitude (deg)')
    plt.colorbar(im, ax=ax)
    
    # Profile comparison at equator
    ax = axes[1, 2]
    lat_idx_num = n_num // 2
    ax.plot(np.degrees(lmbd_num), H * h_init_num[:, lat_idx_num], 'k--', linewidth=2, label='Initial')
    ax.plot(np.degrees(lmbd_num), H * h_numerical[:, lat_idx_num], 'g-', linewidth=2, label='Semi-Lagrangian')
    ax.plot(np.degrees(lmbd_num), H * h_pinn_compare[:, lat_idx_num], 'b-', linewidth=2, label='PINN')
    ax.set_xlabel('Longitude (deg)')
    ax.set_ylabel('h')
    ax.set_title(f'Profile at θ=0° (t={tfinal})')
    ax.legend()
    ax.grid(True)
    
    plt.tight_layout()
    plt.suptitle(f'PINN vs Numerical Comparison - Test Case {test_case}', fontsize=14, y=1.02)
    plt.savefig(f'comparison_test{test_case}_epochs{epochs}.png', dpi=150, bbox_inches='tight')
    plt.close()
    
    # Summary
    print("\n" + "="*60)
    print("NUMERICAL COMPARISON COMPLETE")
    print(f"Comparison plot: comparison_test{test_case}_epochs{epochs}.png")
    print("="*60)
