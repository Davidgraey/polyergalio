import numpy as np
from numpy.typing import NDArray

from polyergalio.generators.base_generator import TaskGenerator
from polyergalio.generators.generator_configs import WorldConfig
from polyergalio.generators.generator_constants import VehicleAction, VehicleFeature


def wrap_angle(angle: NDArray) -> NDArray:
    """Wrap angles into [-pi, pi)."""
    return (angle + np.pi) % (2 * np.pi) - np.pi


def vehicle_positions(frames: NDArray) -> NDArray:
    """(..., vehicles, 2) arena x, y of every vehicle from (..., vehicles * len(VehicleFeature)) frames."""
    vehicles = frames.reshape(*frames.shape[:-1], -1, len(VehicleFeature))
    return 2 * vehicles[..., [VehicleFeature.X, VehicleFeature.Y]] - 1


def drive(frame: NDArray, actions: NDArray, time_step: float = WorldConfig.time_step, max_turn: float = WorldConfig.max_turn) -> NDArray:
    """
    Where the controlled vehicle goes from a frame under given actions, by the arena's own rules.

    Parameters
    ----------
    frame : (episodes, vehicles * len(VehicleFeature)) starting frames
    actions : (episodes, steps, len(VehicleAction)) an action per tick, the first taken in `frame`

    Returns
    -------
    (episodes, steps, 2) arena x, y after each action
    """
    position = vehicle_positions(frame)[:, 0]
    heading = np.arctan2(2 * frame[:, VehicleFeature.SIN] - 1, 2 * frame[:, VehicleFeature.COS] - 1)
    speed = frame[:, VehicleFeature.SPEED]
    path = []
    for action in np.moveaxis(actions, 1, 0):
        heading = heading + action[:, VehicleAction.TURN] * max_turn
        speed = np.clip(speed + 0.1 * action[:, VehicleAction.ACCELERATE], 0.2, 1.0)
        position = position + time_step * speed[:, None] * np.stack([np.cos(heading), np.sin(heading)], axis=-1)
        path.append(position)
    return np.stack(path, axis=1)


class ToyWorld(TaskGenerator):
    """
    Vehicles on a square arena, vehicle 0 controlled and the rest drifting.

    The drifters switch at random between turning left, straight and right, so the next frame is a mixture and
    not a point.
    """

    def generate(self, config: WorldConfig):
        """
        Returns
        -------
        X : (episodes, length, vehicles * len(VehicleFeature)) frames scaled to [0, 1]; a vehicle
            that overshoots the arena edge leaves that range briefly
        y : (episodes, length, len(VehicleAction)) the controlled vehicle's action chosen at each tick, which leads
            to the next frame
        meta : frame layout and the arena's settings
        """
        frames, actions = self.rollout(config)
        meta = dict(
            num_vehicles=config.num_vehicles,
            feature_names=tuple(feature.name.lower() for feature in VehicleFeature),
            action_names=tuple(action.name.lower() for action in VehicleAction),
            time_step=config.time_step,
            wall_radius=config.wall_radius,
        )
        if config.verbose:
            print(f"World: frames{frames.shape}, actions{actions.shape}")
        return frames, actions, meta

    def steer_to_center(self, position: NDArray, heading: NDArray, wall_radius: float) -> tuple[NDArray, NDArray]:
        """Heading error towards the arena centre and a mask of vehicles outside the wall radius."""
        to_center = np.arctan2(-position[..., 1], -position[..., 0])
        outside = np.hypot(position[..., 0], position[..., 1]) > wall_radius
        return wrap_angle(to_center - heading), outside

    def frame(self, position: NDArray, heading: NDArray, speed: NDArray) -> NDArray:
        """(episodes, vehicles * len(VehicleFeature)) the vehicles' state, with the arena scaled to [0, 1]."""
        columns = {
            VehicleFeature.X: (position[..., 0] + 1) / 2,
            VehicleFeature.Y: (position[..., 1] + 1) / 2,
            VehicleFeature.COS: (np.cos(heading) + 1) / 2,
            VehicleFeature.SIN: (np.sin(heading) + 1) / 2,
            VehicleFeature.SPEED: speed,
        }
        return np.stack([columns[feature] for feature in VehicleFeature], axis=-1).reshape(len(position), -1)

    def rollout(self, config: WorldConfig) -> tuple[NDArray, NDArray]:
        """The frames and actions of `generate`."""
        shape = (config.num_samples, config.num_vehicles)
        position = self.rng.uniform(-0.5, 0.5, size=(*shape, 2))
        heading = self.rng.uniform(-np.pi, np.pi, size=shape)
        speed = self.rng.uniform(0.4, 0.8, size=shape)
        mode = self.rng.integers(-1, 2, size=shape)
        wander = np.zeros((config.num_samples, len(VehicleAction)))
        frames, actions = [], []

        for _ in range(config.episode_length):
            frames.append(self.frame(position, heading, speed))

            wander = 0.85 * wander + 0.5 * self.rng.normal(size=wander.shape)
            steer, outside = self.steer_to_center(position, heading, config.wall_radius)
            turn = np.where(outside[:, 0], np.clip(2.0 * steer[:, 0], -1, 1),
                            np.clip(wander[:, VehicleAction.TURN], -1, 1))
            accelerate = np.clip(wander[:, VehicleAction.ACCELERATE] + 2.0 * (0.6 - speed[:, 0]), -1, 1)
            actions.append(np.stack([turn, accelerate], axis=-1))

            switch = self.rng.random(size=shape) < config.switch_probability
            mode = np.where(switch, self.rng.integers(-1, 2, size=shape), mode)
            heading_change = np.where(outside, np.clip(steer, -config.max_turn, config.max_turn),
                                      mode * config.drift_turn)
            heading_change[:, 0] = turn * config.max_turn
            heading = heading + heading_change
            speed[:, 0] = np.clip(speed[:, 0] + 0.1 * accelerate, 0.2, 1.0)
            direction = np.stack([np.cos(heading), np.sin(heading)], axis=-1)
            position = position + config.time_step * speed[..., None] * direction

        return np.stack(frames, axis=1), np.stack(actions, axis=1)
