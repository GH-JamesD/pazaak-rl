from pettingzoo import AECEnv
from pettingzoo.utils import wrappers
from gymnasium import spaces
import numpy as np
import functools

ACTION_END_TURN = 0
ACTION_STAND = 1
ACTION_PLAY_SIDE_0_POSITIVE_END_TURN = 2
ACTION_PLAY_SIDE_0_NEGATIVE_END_TURN = 3
ACTION_PLAY_SIDE_0_POSITIVE_STAND = 4
ACTION_PLAY_SIDE_0_NEGATIVE_STAND = 5
ACTION_PLAY_SIDE_1_POSITIVE_END_TURN = 6
ACTION_PLAY_SIDE_1_NEGATIVE_END_TURN = 7
ACTION_PLAY_SIDE_1_POSITIVE_STAND = 8
ACTION_PLAY_SIDE_1_NEGATIVE_STAND = 9
ACTION_PLAY_SIDE_2_POSITIVE_END_TURN = 10
ACTION_PLAY_SIDE_2_NEGATIVE_END_TURN = 11
ACTION_PLAY_SIDE_2_POSITIVE_STAND = 12
ACTION_PLAY_SIDE_2_NEGATIVE_STAND = 13
ACTION_PLAY_SIDE_3_POSITIVE_END_TURN = 14
ACTION_PLAY_SIDE_3_NEGATIVE_END_TURN = 15
ACTION_PLAY_SIDE_3_POSITIVE_STAND = 16
ACTION_PLAY_SIDE_3_NEGATIVE_STAND = 17


class PazaakPlayer:
    def __init__(self, player_id, np_random):
        self.np_random = np_random
        self.player_id = player_id
        self.hand = []
        self.board = []
        self.count = 0
        self.status = "alive"
        self.score = 0

    def reset_for_round(self):
        self.count = 0
        self.board = []
        self.status = "alive"


class PazaakJudger:
    def __init__(self, np_random):
        self.np_random = np_random

    def judge_set(self, players):
        p1, p2 = players
        if p1.status == p2.status == "alive":
            return None

        if p1.status == "bust" and p2.status == "stand":
            p2.score += 1
        elif p2.status == "bust" and p1.status == "stand":
            p1.score += 1
        elif p1.status == "stand" and p2.status == "stand":
            if p1.count > p2.count:
                p1.score += 1
            elif p2.count > p1.count:
                p2.score += 1

    def judge_game(self, players):
        winners = {}
        p1, p2 = players
        if p1.score >= 3:
            winners["player_0"] = 1
        elif p2.score >= 3:
            winners["player_1"] = 1
        return winners


def env(render_mode=None):
    """Factory function to create wrapped environment."""
    env = raw_env(render_mode=render_mode)
    env = wrappers.CaptureStdoutWrapper(env)
    env = wrappers.AssertOutOfBoundsWrapper(env)
    env = wrappers.OrderEnforcingWrapper(env)
    return env


class raw_env(AECEnv):
    """PettingZoo AEC environment for Pazaak."""
    
    metadata = {
        "render_modes": ["human"],
        "name": "pazaak_v0",
        "is_parallelizable": False,
    }

    def __init__(self, render_mode=None):
        super().__init__()
        self.render_mode = render_mode
        
        self.possible_agents = ["player_0", "player_1"]
        
        self.np_random = np.random.default_rng()
        self.judger = PazaakJudger(self.np_random)
        self.players = [PazaakPlayer(0, self.np_random),
                        PazaakPlayer(1, self.np_random)]
        self.TARGET = 20
        
        self.agents = []
        self.agent_selection = None
        
        self._observation_space = spaces.Dict({
            "my_hand_onehot": spaces.Box(0, 1, shape=(4, 18), dtype=np.int8),
            "my_hand_mask": spaces.Box(0, 1, shape=(4,), dtype=np.int8),
            "player_0_round_score": spaces.Box(-30, 30, shape=(1,), dtype=np.int32),
            "player_1_round_score": spaces.Box(-30, 30, shape=(1,), dtype=np.int32),
            "player_0_round_wins": spaces.Box(0, 1, shape=(4,), dtype=np.int8),
            "player_1_round_wins": spaces.Box(0, 1, shape=(4,), dtype=np.int8),
            "player_0_cards_remaining": spaces.Box(0, 4, shape=(1,), dtype=np.int8),
            "player_1_cards_remaining": spaces.Box(0, 4, shape=(1,), dtype=np.int8),
            "player_0_status": spaces.Box(0, 1, shape=(3,), dtype=np.int8),
            "player_1_status": spaces.Box(0, 1, shape=(3,), dtype=np.int8),
            "action_mask": spaces.MultiBinary(18)
        })
        
        self._action_space = spaces.Discrete(18)
        
        self.rewards = {agent: 0 for agent in self.agents}
        self._cumulative_rewards = {agent: 0 for agent in self.agents}
        self.terminations = {agent: False for agent in self.agents}
        self.truncations = {agent: False for agent in self.agents}
        self.infos = {agent: {} for agent in self.agents}

    @functools.lru_cache(maxsize=None)
    def observation_space(self, agent):
        return self._observation_space

    @functools.lru_cache(maxsize=None)
    def action_space(self, agent):
        return self._action_space

    def observe(self, agent):
        agent_id = int(agent.split("_")[1])
        return self._get_obs(agent_id)

    def reset(self, seed=None, options=None):
        if seed is not None:
            self.np_random = np.random.default_rng(seed)
        
        self.agents = self.possible_agents[:]
        
        for p in self.players:
            p.score = 0
            p.reset_for_round()
        
        self.rewards = {agent: 0 for agent in self.agents}
        self._cumulative_rewards = {agent: 0 for agent in self.agents}
        self.terminations = {agent: False for agent in self.agents}
        self.truncations = {agent: False for agent in self.agents}
        self.infos = {agent: {} for agent in self.agents}
        
        self.agent_selection = "player_0"
        
        deck = np.arange(18)
        self.players[0].hand = self.np_random.choice(deck, 4, replace=False).tolist()
        self.players[1].hand = self.np_random.choice(deck, 4, replace=False).tolist()
        
        # Draw initial card for player_0 who goes first
        self._draw_main_card(0)

    def step(self, action):
        if self.terminations[self.agent_selection] or self.truncations[self.agent_selection]:
            return self._was_dead_step(action)
        
        agent = self.agent_selection
        agent_id = int(agent.split("_")[1])
        player = self.players[agent_id]
        opponent = self.players[1 - agent_id]
        
        self.rewards = {a: 0 for a in self.agents}
        
        legal = self._legal_actions(agent_id)
        if action not in legal:
            self.rewards[agent] = -1.0
            self.terminations[agent] = True
            self.infos[agent] = {"illegal_action": True}
            other_agent = self.agents[1 - agent_id]
            self.terminations[other_agent] = True
            for a in self.agents:
                self._cumulative_rewards[a] += self.rewards[a]
            self.agent_selection = other_agent
            return
        
        atype = self._decode_action(action)
        if atype[0] == "end_turn":
            if player.count > self.TARGET:
                player.status = "bust"
        elif atype[0] == "stand":
            player.status = "bust" if player.count > self.TARGET else "stand"
        elif atype[0] == "play_card":
            _, slot, sign, end_turn, stand = atype
            self._play_card(player, slot, sign)
            if player.status != "bust" and stand:
                player.status = "stand"
        
        both_done = all(p.status in ("stand", "bust") for p in self.players)
        
        if both_done:
            self.judger.judge_set(self.players)
            
            if self.players[0].score > self.players[1].score:
                self.rewards["player_0"] = 0.1
                self.rewards["player_1"] = -0.1
            elif self.players[1].score > self.players[0].score:
                self.rewards["player_0"] = -0.1
                self.rewards["player_1"] = 0.1
            
            winners = self.judger.judge_game(self.players)
            if winners:
                if "player_0" in winners:
                    self.rewards["player_0"] = 1.0
                    self.rewards["player_1"] = -1.0
                else:
                    self.rewards["player_0"] = -1.0
                    self.rewards["player_1"] = 1.0
                
                self.terminations = {a: True for a in self.agents}
                self.agent_selection = "player_1" if agent == "player_0" else "player_0"
            else:
                self._reset_round()
                self.agent_selection = "player_0"
        else:
            opponent_agent = "player_1" if agent == "player_0" else "player_0"
            opponent_id = 1 - agent_id
            
            if opponent.status == "alive":
                self.agent_selection = opponent_agent
                self._draw_main_card(opponent_id)
            else:
                self.agent_selection = agent
                self._draw_main_card(agent_id)
        
        for a in self.agents:
            self._cumulative_rewards[a] += self.rewards[a]

    def _was_dead_step(self, action):
        current_idx = self.agents.index(self.agent_selection)
        self.agent_selection = self.agents[1 - current_idx]

    def _draw_main_card(self, player_id):
        draw_val = int(self.np_random.integers(1, 11))
        self.players[player_id].board.append(draw_val)
        self.players[player_id].count += draw_val

    def _decode_action(self, action):
        if action == ACTION_END_TURN:
            return ("end_turn", None, None, None, None)
        elif action == ACTION_STAND:
            return ("stand", None, None, None, None)
        else:
            slot = (action - 2) // 4
            offset = (action - 2) % 4
            sign = 1 if offset in (0, 2) else -1
            end_turn = offset in (0, 1)
            stand = offset in (2, 3)
            return ("play_card", slot, sign, end_turn, stand)

    def _play_card(self, player, card_idx, sign_choice=None):
        if card_idx >= len(player.hand) or player.hand[card_idx] is None:
            return
        
        card_id = player.hand[card_idx]
        card_value = self._card_value(card_id, sign_choice)
        player.count += card_value
        player.board.append(card_value)
        player.hand[card_idx] = None
        
        if player.count > self.TARGET:
            player.status = "bust"

    def _card_value(self, card_id, sign_choice=None):
        if card_id is None:
            return 0
        
        val = (card_id % 6) + 1
        if card_id < 6:
            return +val
        elif card_id < 12:
            return -val
        else:
            if sign_choice is None:
                raise ValueError("sign_choice required for ± cards")
            return val * sign_choice

    def _reset_round(self):
        for p in self.players:
            p.reset_for_round()
        # Start new round with player_0, draw their first card
        self.agent_selection = "player_0"
        self._draw_main_card(0)

    def _get_obs(self, agent_id):
        p = self.players[agent_id]
        p0 = self.players[0]
        p1 = self.players[1]
        
        hand_onehot = np.zeros((4, 18), dtype=np.int8)
        hand_mask = np.zeros(4, dtype=np.int8)
        for i, card in enumerate(p.hand):
            if card is not None:
                hand_onehot[i, card] = 1
                hand_mask[i] = 1
        
        mask = np.zeros(18, dtype=np.int8)
        for a in self._legal_actions(agent_id):
            mask[a] = 1
        
        def encode_status(status):
            vec = np.zeros(3, dtype=np.int8)
            if status == "alive":
                vec[0] = 1
            elif status == "stand":
                vec[1] = 1
            elif status == "bust":
                vec[2] = 1
            return vec
        
        obs = {
            "my_hand_onehot": hand_onehot,
            "my_hand_mask": hand_mask,
            "player_0_round_score": np.array([p0.count], dtype=np.int32),
            "player_1_round_score": np.array([p1.count], dtype=np.int32),
            "player_0_round_wins": self._one_hot(p0.score, 4),
            "player_1_round_wins": self._one_hot(p1.score, 4),
            "player_0_cards_remaining": np.array([sum(1 for c in p0.hand if c is not None)], dtype=np.int8),
            "player_1_cards_remaining": np.array([sum(1 for c in p1.hand if c is not None)], dtype=np.int8),
            "player_0_status": encode_status(p0.status),
            "player_1_status": encode_status(p1.status),
            "action_mask": mask.astype(np.int8)
        }
        
        return obs

    def _one_hot(self, value, size):
        vec = np.zeros(size, dtype=np.int8)
        idx = min(value, size - 1)
        vec[idx] = 1
        return vec

    def _legal_actions(self, pid):
        player = self.players[pid]
        legal = set()
        
        # If player has stood or bust, they have NO legal actions
        # AEC will still call them, but they can't do anything
        if player.status in ["bust", "stand"]:
            return sorted(legal)  # Empty set
        
        legal.add(ACTION_END_TURN)
        legal.add(ACTION_STAND)
        
        for i, c in enumerate(player.hand):
            if c is None:
                continue
            
            base = 2 + 4 * i
            if c < 6:
                legal.update([base + 0, base + 2])
            elif c < 12:
                legal.update([base + 1, base + 3])
            else:
                legal.update([base + 0, base + 1, base + 2, base + 3])
        
        return sorted(legal)

    def _card_str(self, card_id):
        if card_id is None:
            return "None"
        val = (card_id % 6) + 1
        if card_id < 6:
            return f"+{val}"
        elif card_id < 12:
            return f"-{val}"
        else:
            return f"±{val}"

    def render(self):
        if self.render_mode != "human":
            return
        
        p0, p1 = self.players
        
        def fmt_hand(p):
            return [self._card_str(c) for c in p.hand]
        
        print("\n--- Pazaak ---")
        print(f"P0: count={p0.count:<2} status={p0.status:<6} score={p0.score:<2} hand={fmt_hand(p0)}")
        print(f"P1: count={p1.count:<2} status={p1.status:<6} score={p1.score:<2} hand={fmt_hand(p1)}")
        print(f"Current agent: {self.agent_selection}\n")