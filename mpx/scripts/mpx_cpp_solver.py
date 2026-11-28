"""Numerical backend of the C++ MPX nodes (mpx_node_cpp = MPC, mpx_wbc_node = WBC).

ROS callbacks, scheduling and mode handling live in C++. JAX/XLA and MuJoCo
retain the exact numerical implementation of mpx_tita. This is deliberately not
a native C++ rewrite of the MPC/WBC optimizer. Independent of the Python node
(mpx_node_python.py).
"""
import gc
import os
from functools import partial
import sys
from pathlib import Path

# mpx_tita: the copy installed next to this file, else the source tree.
sys.path.insert(0, str(Path(__file__).absolute().parent / "python"))
sys.path.append(str(Path(__file__).resolve().parents[1] / "mpx_tita"))

# Small solves for one robot: CPU backend only (set before importing JAX), and no
# BLAS/Eigen thread pools competing with Gazebo. The C++ nodes set the same.
os.environ["JAX_PLATFORMS"] = "cpu"
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault(
    "XLA_FLAGS", "--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=1"
)

import jax
import jax.numpy as jnp
import mujoco
import numpy as np

import mpx.config.config_tita as config
from mpx.utils.mpc_wrapper_dfcip import BatchedMPCControllerWrapper, ControlSol, MPCState
from mpx.utils.ros_model import model_from_description

jax.config.update("jax_enable_x64", True)
# The callers own their solver threads; a second dispatch queue adds latency for
# these small CPU solves.
jax.config.update("jax_cpu_enable_async_dispatch", False)

# The C++ node calls the MPC and the WBC from two threads. JAX releases the GIL
# while XLA runs; a short switch interval keeps the WBC thread from waiting up to
# the default 5 ms for the GIL while the MPC thread runs Python dispatch code.
sys.setswitchinterval(5e-4)


class Solver:
    def __init__(self, description, mode_controlled, height, log):
        # log: logger callback of the C++ node (unused here, kept for its constructor call).
        # Frequencies come only from config_tita.py (mpc_frequency, whole_body_frequency): the C++
        # nodes read them back from period_ns / wbc_period_ns. The warm start shifts by
        # 1/(mpc_frequency*dt_mpc) nodes (possibly fractional: interpolated in the wrapper).
        self.model, self.config = model_from_description(description, config)
        # Nominal command for the compilation; height None = config_tita.py com_z_to_track.
        self._command = (0., 0., 0., float(self.config.com_z_to_track if height is None else height))
        self.data = mujoco.MjData(self.model)
        if mode_controlled:
            self.config.q0 = np.asarray(config.q0, dtype=float).copy()
            self.data.qpos[7:] = self.config.q0
            mujoco.mj_forward(self.model, self.data)
        self.base_id = mujoco.mj_name2id(
            self.model, mujoco.mjtObj.mjOBJ_BODY, self.config.base_body_name)
        self.contact_ids = [mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, n)
                            for n in self.config.contact_frame]
        self.joint_addresses = []
        for n in self.config.joints_name:
            i = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, n)
            self.joint_addresses.append((int(self.model.jnt_qposadr[i]),
                                         int(self.model.jnt_dofadr[i])))
        self.mpc = BatchedMPCControllerWrapper(self.config, n_env=1, model=self.model)
        self.mpc_state = self.mpc.init_state()
        self.theta_prev = np.asarray(0., dtype=np.float64)
        self.period_ns = round(1e9 / self.config.mpc_frequency)  # MPC period (mpx_node_cpp)
        self.wbc_period_ns = round(1e9 / self.config.whole_body_frequency)  # WBC period (mpx_wbc_node)
        self.joint_names = list(self.config.joints_name)
        self.effort_limits = np.asarray(self.config.effort_limits, dtype=float).tolist()
        self.nq, self.nv = self.model.nq, self.model.nv
        # Split MPC / WBC (C++ node): separate MjData and heading unwrap per thread.
        self.data_wbc = mujoco.MjData(self.model)
        self.theta_wbc = np.asarray(0., dtype=np.float64)
        # Live WBC state: its sol is replaced by the MPC input at every call; its integral field is
        # the memory of the WBC integral terms, updated by whole_body_run (mpx_tita).
        self._wbc_template = self.mpc.init_state()
        # Phases (config.weight_phases; the C++ nodes pass the phase index): MPC weight matrix and
        # WBC entry ("weights" plus the integral limits) of each.
        self.phases = tuple(self.config.weight_phases)
        self._mpc_weights = [self.mpc.weight_matrix(self.config.W_mpc[p]["weights"]) for p in self.phases]
        # Phase weights are runtime inputs of the jitted MPC and WBC: one compilation each for
        # every phase.
        self._plan_jit = jax.jit(self.plan_controller)
        self._wbc_jit = jax.jit(self.wbc_controller)
        self._wbc_weights = [jax.tree.map(jnp.asarray, self.config.W_wbc[p]["weights"]) for p in self.phases]
        self._wbc_limits = [jax.tree.map(jnp.asarray, self.mpc.integral_limits(p)) for p in self.phases]
        self.horizon = int(self.config.N)
        self.nu = int(self.config.nu)
        self.dt_mpc_ns = int(round(self.config.dt_mpc * 1e9))
        self.dof_addresses = [dof for _, dof in self.joint_addresses]

    def raw_state_from(self, data):
        """COM, COM velocity and wheel contacts (centers, rotations, radii, velocities)."""
        centers = data.geom_xpos[self.contact_ids].copy()
        rotations = data.geom_xmat[self.contact_ids].reshape(2, 3, 3).copy()
        radii = self.model.geom_size[self.contact_ids, 0].copy()
        wheel_velocities = np.zeros((2, 3))
        spatial_velocity = np.zeros(6)
        for i, geom_id in enumerate(self.contact_ids):
            mujoco.mj_objectVelocity(self.model, data, mujoco.mjtObj.mjOBJ_GEOM, int(geom_id),
                                     spatial_velocity, 0)  # world frame
            wheel_velocities[i] = spatial_velocity[3:6]
        return (data.subtree_com[self.base_id].copy(), data.subtree_linvel[self.base_id].copy(),
                centers, rotations, radii, wheel_velocities)

    def prepare(self, qpos, qvel, reset):
        qpos, qvel = np.asarray(qpos), np.asarray(qvel)
        if qpos.shape != (self.nq,) or qvel.shape != (self.nv,):
            raise ValueError('Invalid generalized state dimensions')
        self.data.qpos[:] = qpos
        self.data.qvel[:] = qvel
        if not (np.all(np.isfinite(qpos)) and np.all(np.isfinite(qvel))):
            raise ValueError('Non-finite feedback state')
        mujoco.mj_forward(self.model, self.data)
        mujoco.mj_subtreeVel(self.model, self.data)
        self.raw = self.raw_state_from(self.data)
        if reset:
            self.theta_prev = np.asarray(0., dtype=np.float64)
            self.mpc_state = self.mpc.init_state()
            _, x0, _ = self.mpc.process_state(*self.raw, self.theta_prev)
            self.mpc_state = self.mpc.init_state(x0)
        nominal = (abs(qpos[2] - self.config.robot_height) < .05 and
                   np.max(np.abs(qpos[7:] - np.asarray(self.config.q0))) < .05)
        return np.concatenate((self.raw[0], self.raw[1], self.raw[2].ravel(),
                               qpos[3:7], [float(nominal)]))

    # ── Split MPC / WBC (hierarchical C++ node) ─────────────────────────────
    # MPC and WBC stay the MPX JAX functions; only their scheduling is split.

    def plan_controller(self, mpc_state, theta_prev, raw, command, W):
        """MPC only: same computation as BatchedMPCControllerWrapper.run, also returning the plan.

        run() keeps only U[:, 0] (state.sol) and the shifted warm start. The whole input plan U goes
        in the trajectory message; the WBC uses its first input U[0] and takes its references from
        its own measured state (wbc_controller).
        """
        mpc = self.mpc
        _, x0, theta_prev = mpc.process_state(*raw, theta_prev)
        x0 = x0[None, :]
        x_ref, u_ref, rates = mpc._ref_gen(x0, command, mpc_state.ref_rate)
        reference = jnp.concatenate([x_ref, u_ref], axis=-1)
        X, U, D = mpc.solve(reference, None, x0, mpc_state.X0_shifted, mpc_state.U0_shifted, W=W)
        D = jnp.nan_to_num(D, nan=0.0, posinf=0.0, neginf=0.0)
        shifted = mpc.shift_warm_start
        new_state = MPCState(
            sol=ControlSol(a=U[:, 0, 0], ac_z=U[:, 0, 1], alpha=U[:, 0, 2], grf=U[:, 0, 3:]),
            X0_shifted=shifted(X), U0_shifted=shifted(U), D0_shifted=shifted(D),
            ref_rate=mpc.rate_ahead(rates),  # the next solve continues the reference from here
            integral=mpc_state.integral,
        )
        ok = jnp.all(jnp.isfinite(X)) & jnp.all(jnp.isfinite(U))
        return new_state, theta_prev, U[0], ok  # U[0]: the plan of the one batch entry (N, nu)

    def phase_index(self, name):
        """Index of a weight phase in config.weight_phases (what the C++ nodes exchange)."""
        return self.phases.index(name)

    def wbc_controller(self, template, theta_prev, raw, qpos, qvel, u, ww, wp, phase_id):
        """WBC on the current measured state: references = that state integrated over
        wbc_lookahead_dt with u = the first input U[0] of the latest MPC plan, held until the next
        plan (as mjx_tita.py; _build_desired_impl).
        template: the live WBC state (its integral memory is updated and returned)."""
        tita_state, x0, theta_prev = self.mpc.process_state(*raw, theta_prev)
        state = template.replace(sol=ControlSol(
            a=u[None, 0], ac_z=u[None, 1], alpha=u[None, 2], grf=u[None, 3:]))
        state, tau, qddot, fl, fr, desired = self.mpc.whole_body_run(
            state, x0, qpos, qvel,
            tita_state[6:9][None, :], tita_state[9:12][None, :],
            tita_state[12:15][None, :], tita_state[15:18][None, :],
            ww=ww, wp=wp, phase_id=phase_id,
        )
        flags = jnp.array([
            jnp.all(jnp.isfinite(desired)), jnp.all(jnp.isfinite(qddot)),
            jnp.all(jnp.isfinite(fl)) & jnp.all(jnp.isfinite(fr)),
        ])
        return tau[0], qddot[0], theta_prev, flags, state

    def _nominal_raw(self):
        data = mujoco.MjData(self.model)
        data.qpos[:3] = [0.0, 0.0, self.config.robot_height]
        data.qpos[3:7] = [1.0, 0.0, 0.0, 0.0]
        data.qpos[7:] = self.config.q0
        mujoco.mj_forward(self.model, data)
        mujoco.mj_subtreeVel(self.model, data)
        return data, self.raw_state_from(data), np.asarray([self._command], dtype=np.float64)

    def compile_plan(self):
        """JIT-compile the MPC on the nominal posture; the live MPC state is untouched."""
        _, raw, command = self._nominal_raw()
        state, theta = self.mpc.init_state(), np.asarray(0., dtype=np.float64)
        for _ in range(3):
            state, theta, U, ok = self._plan_call(0)(state, theta, raw, command)
            jax.block_until_ready(state)
            if not bool(ok):
                raise RuntimeError('MPX MPC warm-up produced an invalid trajectory')
        self.mpc_state = self.mpc.init_state()
        self.theta_prev = np.asarray(0., dtype=np.float64)
        gc.collect()
        gc.freeze()
        return np.asarray(U)

    def compile_wbc(self):
        """JIT-compile the WBC on the nominal posture with the nominal MPC input (the gains are
        runtime inputs: no compilation when the MPC node switches phase)."""
        data, raw, command = self._nominal_raw()
        u = np.asarray(self.config.u_ref, dtype=np.float64)
        for _ in range(3):
            tau, qddot, _, flags, _ = self._wbc_call(0)(
                self._wbc_template, np.asarray(0., dtype=np.float64), raw,
                data.qpos.copy()[None, :], data.qvel.copy()[None, :], u)
            jax.block_until_ready(tau)
            if not np.all(np.asarray(flags)) or not np.all(np.isfinite(tau)):
                raise RuntimeError('MPX WBC warm-up produced invalid control')
        self.theta_wbc = np.asarray(0., dtype=np.float64)
        gc.collect()
        gc.freeze()

    def compile_split(self):
        """Both (single-process use, benchmark)."""
        U = self.compile_plan()
        self.compile_wbc()
        return U

    def _plan_call(self, phase):
        """Jitted MPC with the weights of a phase: (mpc_state, theta_prev, raw, command)."""
        return partial(self._plan_jit, W=self._mpc_weights[phase])

    def _wbc_call(self, phase):
        """Jitted WBC with the gains, integral limits and index of a phase: wbc_controller without
        ww, wp, phase_id (runtime inputs: one compilation for every phase)."""
        return partial(self._wbc_jit, ww=self._wbc_weights[phase], wp=self._wbc_limits[phase],
                       phase_id=jnp.asarray(float(phase)))

    def plan(self, command, phase=0):
        """One MPC solve on the state of the last prepare(); returns the input plan U flattened
        (N*nu, row-major).

        phase: index of the weight phase in config.weight_phases (W_mpc entry), 0 = "W".
        """
        command = np.asarray(command, dtype=np.float64)
        state, theta, U, ok = self._plan_call(phase)(
            self.mpc_state, self.theta_prev, self.raw, command[None, :])
        U = np.asarray(U)
        if not bool(ok) or U.shape != (self.horizon, self.nu):
            raise ValueError('Invalid MPC result; keeping the previous trajectory')
        self.mpc_state, self.theta_prev = state, theta
        return U.ravel()

    def prepare_wbc(self, qpos, qvel, reset):
        qpos, qvel = np.asarray(qpos), np.asarray(qvel)
        if qpos.shape != (self.nq,) or qvel.shape != (self.nv,):
            raise ValueError('Invalid generalized state dimensions')
        if not (np.all(np.isfinite(qpos)) and np.all(np.isfinite(qvel))):
            raise ValueError('Non-finite feedback state')
        data = self.data_wbc
        data.qpos[:] = qpos
        data.qvel[:] = qvel
        mujoco.mj_forward(self.model, data)
        mujoco.mj_subtreeVel(self.model, data)
        self.raw_wbc = self.raw_state_from(data)
        if reset:
            self.theta_wbc = np.asarray(0., dtype=np.float64)
            self._wbc_template = self.mpc.init_state()  # integral memory back to zero

    def wbc(self, u, phase=0):
        """WBC on the state of the last prepare_wbc(); returns [tau (8), qddot (nv)].

        u: first input U[0] of the latest MPC plan (nu values).
        phase: index of the weight phase in config.weight_phases (W_wbc entry), 0 = "W".
        """
        u = np.asarray(u, dtype=np.float64)
        if u.shape != (self.nu,):
            raise ValueError('Invalid MPC input dimension')
        # The integral terms (Ki_com, Ki_base, Ki_wheel) are updated inside whole_body_run
        # (mpx_tita, mpc_utils.wbc_integral_update); the memory is kept only on a valid result.
        tau, qddot, theta, flags, state = self._wbc_call(phase)(
            self._wbc_template, self.theta_wbc, self.raw_wbc,
            self.data_wbc.qpos.copy()[None, :], self.data_wbc.qvel.copy()[None, :], u)
        out = np.concatenate((np.asarray(tau), np.asarray(qddot)))
        if out.shape != (8 + self.nv,) or not np.all(np.isfinite(out)) or not np.all(np.asarray(flags)):
            raise ValueError('Invalid WBC result; holding the last valid command')
        self.theta_wbc = theta
        self._wbc_template = state
        return out
