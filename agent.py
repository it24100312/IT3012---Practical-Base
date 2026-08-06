"""Agent implementations used by the grid-world labs."""

import random


class GreedyGridAgent:
    """A simple agent that tries to move around systematically to clear the grid."""

    def __init__(self):
        self.actions_pool = ['Up', 'Down', 'Left', 'Right']

    def sense_and_act(self, percept: dict) -> str:
        return random.choice(self.actions_pool)


class SimpleReflexAgent:
    """Condition-action agent with no internal memory."""

    def sense_and_act(self, percept: dict) -> str:
        if percept.get('food_here'):
            return 'Suck'
        if percept.get('wall_ahead'):
            return 'TurnLeft'
        return 'Forward'


class ModelBasedAgent:
    """Reflex agent that keeps a small internal state to break loops."""

    def __init__(self):
        self.visited_states = set()
        self.last_action = None
        self.last_percept = None
        self.turn_preference = 'TurnLeft'

    def _state_key(self, percept: dict) -> tuple:
        return (
            bool(percept.get('wall_ahead')),
            bool(percept.get('food_here')),
        )

    def sense_and_act(self, percept: dict) -> str:
        state_key = self._state_key(percept)
        repeated_state = state_key in self.visited_states

        self.visited_states.add(state_key)
        self.last_percept = dict(percept)

        if percept.get('food_here'):
            self.last_action = 'Suck'
            return self.last_action

        if percept.get('wall_ahead'):
            action = 'TurnRight' if repeated_state and self.turn_preference == 'TurnLeft' else 'TurnLeft'
            self.turn_preference = 'TurnRight' if action == 'TurnLeft' else 'TurnLeft'
            self.last_action = action
            return action

        if repeated_state and self.last_action == 'Forward':
            action = self.turn_preference
            self.turn_preference = 'TurnRight' if action == 'TurnLeft' else 'TurnLeft'
            self.last_action = action
            return action

        self.last_action = 'Forward'
        return self.last_action