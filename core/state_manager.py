import copy
from datetime import datetime


class ProjectState:
    def __init__(self, df=None, vars_config=None, description="Initial State"):
        self.df = df.copy() if df is not None else None
        self.vars_config = copy.deepcopy(vars_config) if vars_config is not None else {
            "Y": [],
            "X": [],
            "Controls": [],
            "Mediators": [],
            "Moderators": [],
            "Replace_Y": [],
            "Replace_X": [],
            "Group": [],
            "Instruments": [],
        }
        self.description = description


class StateManager:
    def __init__(self):
        self.history = []
        self.current_index = -1
        self.spec_log = []
        self.push(ProjectState(description="Empty State"))

    def push(self, state: ProjectState):
        if self.current_index < len(self.history) - 1:
            self.history = self.history[: self.current_index + 1]

        self.history.append(state)
        self.current_index += 1

    def log_spec(self, spec_dict: dict):
        """记录一次回归的完整规格到规格日志。"""
        entry = {
            "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            **spec_dict,
        }
        self.spec_log.append(entry)

    def get_spec_log(self) -> list:
        return list(self.spec_log)

    def undo(self) -> bool:
        if self.can_undo():
            self.current_index -= 1
            return True
        return False

    def redo(self) -> bool:
        if self.can_redo():
            self.current_index += 1
            return True
        return False

    def can_undo(self) -> bool:
        return self.current_index > 0

    def can_redo(self) -> bool:
        return self.current_index < len(self.history) - 1

    def get_current_state(self) -> ProjectState:
        if 0 <= self.current_index < len(self.history):
            return self.history[self.current_index]
        return None

    def get_history_descriptions(self) -> list:
        return [state.description for state in self.history]
