#  Copyright (c) ProrokLab.
#
#  This source code is licensed under the license found in the
#  LICENSE file in the root directory of this source tree.

from vmas.simulator.dynamics.common import Dynamics


class Holonomic(Dynamics):
    @property
    def needed_action_size(self) -> int:
        return 2

    def process_action(self):
        # 论文第 3 节的全向运动模型允许沿世界坐标的 x、y 轴直接施力，无需先转向。
        # 这两列是式 (1) 的动作力，实际位移还取决于质量、原速度和其他外力。
        self.agent.state.force = self.agent.action.u[:, : self.needed_action_size]
