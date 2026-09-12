"""Agent implementations used by the grid-world labs."""

import random
import heapq
import math
from collections import deque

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

class SearchAgent:
    def __init__(self):
        self.plan = []
        self.active_algo = 'BFS'

    def _get_neighbors(self, position, walls, grid_size):
        width, height = grid_size
        x, y = position

        candidates = [
            ('Up', (x, y + 1)),
            ('Right', (x + 1, y)),
            ('Down', (x, y - 1)),
            ('Left', (x - 1, y))
        ]

        for action, next_position in candidates:
            next_x, next_y = next_position

            if (
                0 <= next_x < width
                and 0 <= next_y < height
                and next_position not in walls
            ):
                yield action, next_position

    def bfs_search(self, start_pos, goal_pos, walls, grid_size):
        start_pos = tuple(start_pos)
        goal_pos = tuple(goal_pos)
        walls = {tuple(wall) for wall in walls}

        frontier = deque([(start_pos, [])])
        reached = {start_pos}

        while frontier:
            current_pos, path = frontier.popleft()

            if current_pos == goal_pos:
                return path

            for action, next_pos in self._get_neighbors(current_pos, walls, grid_size):
                if next_pos not in reached:
                    reached.add(next_pos)
                    frontier.append((next_pos, path + [action]))

        return None

    def dfs_search(self, start_pos, goal_pos, walls, grid_size):
        start_pos = tuple(start_pos)
        goal_pos = tuple(goal_pos)
        walls = {tuple(wall) for wall in walls}

        frontier = [(start_pos, [])]
        reached = {start_pos}

        while frontier:
            current_pos, path = frontier.pop()

            if current_pos == goal_pos:
                return path

            for action, next_pos in self._get_neighbors(current_pos, walls, grid_size):
                if next_pos not in reached:
                    reached.add(next_pos)
                    frontier.append((next_pos, path + [action]))
        return None

    def ucs_search(self, start_pos, goal_pos, walls, grid_size):
        start_pos = tuple(start_pos)
        goal_pos = tuple(goal_pos)
        walls = {tuple(wall) for wall in walls}

        frontier = [(0, 0, start_pos, [])]
        reached = {start_pos}
        counter = 1

        while frontier:
            cost, _, current_pos, path = heapq.heappop(frontier)

            if current_pos == goal_pos:
                return path

            for action, next_pos in self._get_neighbors(current_pos, walls, grid_size):
                if next_pos not in reached:
                    reached.add(next_pos)
                    heapq.heappush(
                        frontier,
                        (cost + 1, counter, next_pos, path + [action])
                    )
                    counter += 1

        return None

    def manhattan_distance(self, pos, goal):
        x1, y1 = pos
        x2, y2 = goal
        return abs(x1 - x2) + abs(y1 - y2)

    def euclidean_distance(self, pos, goal):
        x1, y1 = pos
        x2, y2 = goal
        return math.sqrt((x1 - x2) ** 2 + (y1 - y2) ** 2)

    def astar_search(self, start_pos, goal_pos, walls, grid_size, heuristic_type='manhattan'):
        start_pos = tuple(start_pos)
        goal_pos = tuple(goal_pos)
        walls = {tuple(wall) for wall in walls}

        heuristic = self.manhattan_distance if heuristic_type == 'manhattan' else self.euclidean_distance

        frontier = []
        reached_states = set()
        counter = 1

        g_start = 0
        h_start = heuristic(start_pos, goal_pos)
        f_start = g_start + h_start
        heapq.heappush(frontier, (f_start, g_start, start_pos, []))

        while frontier:
            f_cost, g_cost, current_pos, path_taken = heapq.heappop(frontier)

            if current_pos == goal_pos:
                return path_taken

            if current_pos in reached_states:
                continue
            reached_states.add(current_pos)

            for action, next_pos in self._get_neighbors(current_pos, walls, grid_size):
                if next_pos not in reached_states:
                    g_new = g_cost + 1
                    h_new = heuristic(next_pos, goal_pos)
                    f_new = g_new + h_new
                    heapq.heappush(
                        frontier,
                        (f_new, g_new, next_pos, path_taken + [action])
                    )
                    counter += 1

        return None

    def sense_and_act(self, percept):
        if percept.get('food_here'):
            return 'Suck'

        if not self.plan:
            start_pos = tuple(percept['agent_pos'])
            remaining_food = percept['remaining_food']
            foods = [tuple(food) for food in percept['all_food']]
            walls = percept['walls']
            grid_size = percept['grid_size']

            if not foods or remaining_food == 0:
                return 'Suck'

            goal_pos = min(
                foods,
                key=lambda food: abs(food[0] - start_pos[0]) + abs(food[1] - start_pos[1])
            )

            if self.active_algo == 'BFS':
                self.plan = self.bfs_search(start_pos, goal_pos, walls, grid_size) or []
            elif self.active_algo == 'DFS':
                self.plan = self.dfs_search(start_pos, goal_pos, walls, grid_size) or []
            elif self.active_algo == 'UCS':
                self.plan = self.ucs_search(start_pos, goal_pos, walls, grid_size) or []
            elif self.active_algo == 'AStar':
                self.plan = self.astar_search(start_pos, goal_pos, walls, grid_size, heuristic_type='manhattan') or []
            else:
                self.plan = self.bfs_search(start_pos, goal_pos, walls, grid_size) or []

        if self.plan:
            return self.plan.pop(0)

        return 'Suck'