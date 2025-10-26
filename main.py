"""
Pazaak RL Training with Curriculum Learning and Self-Play

Install: pip install stable-baselines3 sb3-contrib wandb torch
"""

import numpy as np
import wandb
from typing import Optional, Dict
import gymnasium as gym
from gymnasium import spaces
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.torch_layers import BaseFeaturesExtractor
from sb3_contrib import MaskablePPO
from sb3_contrib.common.maskable.policies import MaskableActorCriticPolicy
from sb3_contrib.common.wrappers import ActionMasker
import torch
import torch.nn as nn

from pazaak_pettingzoo import raw_env


class RewardShapingWrapper(gym.Wrapper):
    """
    Adds auxiliary rewards to encourage better card management:
    - Penalty for playing cards at suboptimal scores
    - Bonus for reaching 20 exactly
    - Bonus for conserving cards
    """
    
    def __init__(self, env, 
                 card_waste_penalty=0.05,
                 perfect_score_bonus=0.1,
                 card_conservation_bonus=0.02):
        super().__init__(env)
        self.card_waste_penalty = card_waste_penalty
        self.perfect_score_bonus = perfect_score_bonus
        self.card_conservation_bonus = card_conservation_bonus
        self.last_obs = None
    
    def action_masks(self):
        """Pass through to underlying environment."""
        return self.env.action_masks()
    
    def reset(self, **kwargs):
        obs, info = self.env.reset(**kwargs)
        self.last_obs = obs
        return obs, info
    
    def step(self, action):
        obs, reward, terminated, truncated, info = self.env.step(action)
        
        # Extract current game state
        current_score = obs['player_0_round_score'][0]
        cards_left = obs['player_0_cards_remaining'][0]
        
        # Shaped reward starts with original
        shaped_reward = reward
        
        if self.last_obs is not None and action is not None:
            last_score = self.last_obs['player_0_round_score'][0]
            
            # Detect if a card was played (actions 2-17)
            if action >= 2:
                slot = (action - 2) // 4
                offset = (action - 2) % 4
                is_negative = offset in (1, 3)
                is_positive = offset in (0, 2)
                
                # PENALTY: Playing negative card when score is low (wasteful)
                if last_score < 11:
                    shaped_reward -= self.card_waste_penalty
                
                # # PENALTY: Playing positive card when score is high (risky/wasteful)
                # if is_positive and last_score >= 17:
                #     shaped_reward -= self.card_waste_penalty
            
            # BONUS: Reaching exactly 20 (optimal score)
            if current_score == 20 and last_score < 20:
                shaped_reward += self.perfect_score_bonus
            
            # # BONUS: Finishing round with cards in hand (good conservation)
            # if terminated and cards_left > 0:
            #     shaped_reward += self.card_conservation_bonus * cards_left
        
        self.last_obs = obs
        
        return obs, shaped_reward, terminated, truncated, info


class HeuristicOpponent:
    """
    Smarter rule-based opponent that:
    - Uses cards strategically to get closer to 20
    - If score <= 15: end turn (draw card)
    - If score 16-20: stand
    - If score > 20: try to play negative cards to avoid bust
    """
    
    def predict(self, obs, deterministic=False):
        player_1_score = obs['player_1_round_score'][0]
        action_mask = obs['action_mask']
        legal_actions = np.where(action_mask == 1)[0]
        
        if len(legal_actions) == 0:
            return 0, None
        
        if player_1_score <= 15:
            if 0 in legal_actions:
                return 0, None
        elif 16 <= player_1_score <= 20:
            if 1 in legal_actions:
                return 1, None
        else:
            # Over 20: try negative cards (actions 3,5,7,9,11,13,15,17)
            negative_actions = [3, 5, 7, 9, 11, 13, 15, 17]
            available_negative = [a for a in negative_actions if a in legal_actions]
            
            if available_negative:
                return available_negative[0], None
            elif 1 in legal_actions:
                return 1, None
        
        return legal_actions[0], None


class PazaakFeaturesExtractor(BaseFeaturesExtractor):
    """Custom feature extractor for Pazaak dict observations."""
    
    def __init__(self, observation_space: spaces.Dict):
        total_size = 0
        for key, space in observation_space.spaces.items():
            if key != "action_mask":
                total_size += int(np.prod(space.shape))
        super().__init__(observation_space, features_dim=total_size)
        
    def forward(self, observations: Dict[str, torch.Tensor]) -> torch.Tensor:
        features = []
        for key in sorted(observations.keys()):
            if key != "action_mask":
                tensor = observations[key]
                features.append(tensor.reshape(tensor.shape[0], -1))
        return torch.cat(features, dim=1)


class PettingZooToGymWrapper(gym.Env):
    """Wrapper to convert PettingZoo AEC to Gym."""
    
    def __init__(self, env_fn, opponent_policy=None, eval_mode=False):
        self.env = env_fn()
        self.opponent_policy = opponent_policy
        self.eval_mode = eval_mode  # If True, opponent plays deterministically
        self.observation_space = self.env.observation_space("player_0")
        self.action_space = self.env.action_space("player_0")
        self.agent = "player_0"
        self.opponent = "player_1"
        self._current_obs = None
        
    def action_masks(self):
        if self._current_obs is None:
            return np.ones(self.action_space.n, dtype=np.int8)
        return self._current_obs.get("action_mask", np.ones(self.action_space.n, dtype=np.int8))
    
    def reset(self, seed=None, options=None):
        self.env.reset(seed=seed, options=options)
        while self.env.agent_selection != self.agent:
            self._opponent_step()
        obs = self.env.observe(self.agent)
        self._current_obs = obs
        return obs, {}
    
    def step(self, action):
        self.env.step(action)
        
        if self.env.terminations[self.agent] or self.env.truncations[self.agent]:
            obs = self.env.observe(self.agent)
            self._current_obs = obs
            return obs, self.env.rewards[self.agent], \
                   self.env.terminations[self.agent], \
                   self.env.truncations[self.agent], \
                   self.env.infos.get(self.agent, {})
        
        while (self.env.agent_selection == self.opponent and 
               not self.env.terminations[self.opponent] and
               not self.env.truncations[self.opponent]):
            self._opponent_step()
        
        obs = self.env.observe(self.agent)
        self._current_obs = obs
        return obs, self.env.rewards[self.agent], \
               self.env.terminations[self.agent], \
               self.env.truncations[self.agent], \
               self.env.infos.get(self.agent, {})
    
    def _opponent_step(self):
        if self.opponent_policy is not None:
            obs = self.env.observe(self.opponent)
            
            # CRITICAL: Swap observations so opponent sees themselves as player_0
            # The model was trained as player_0, so it expects player_0 to be "me"
            swapped_obs = {
                'my_hand_onehot': obs['my_hand_onehot'],
                'my_hand_mask': obs['my_hand_mask'],
                'player_0_round_score': obs['player_1_round_score'],
                'player_1_round_score': obs['player_0_round_score'],
                'player_0_round_wins': obs['player_1_round_wins'],
                'player_1_round_wins': obs['player_0_round_wins'],
                'player_0_cards_remaining': obs['player_1_cards_remaining'],
                'player_1_cards_remaining': obs['player_0_cards_remaining'],
                'player_0_status': obs['player_1_status'],
                'player_1_status': obs['player_0_status'],
                'action_mask': obs['action_mask'],
            }
            
            # In training, opponent explores (deterministic=False)
            # In evaluation, opponent plays optimally (deterministic=True)
            use_deterministic = self.eval_mode
            
            if isinstance(self.opponent_policy, MaskablePPO):
                action_mask = swapped_obs.get("action_mask", None)
                action, _ = self.opponent_policy.predict(swapped_obs, action_masks=action_mask, 
                                                         deterministic=use_deterministic)
            else:
                action, _ = self.opponent_policy.predict(swapped_obs, deterministic=use_deterministic)
        else:
            obs = self.env.observe(self.opponent)
            action_mask = obs["action_mask"]
            legal_actions = np.where(action_mask == 1)[0]
            action = np.random.choice(legal_actions) if len(legal_actions) > 0 else 0
        self.env.step(action)
    
    def render(self):
        return self.env.render()
    
    def close(self):
        self.env.close()


class WandbMonitorCallback(BaseCallback):
    """Callback for logging metrics."""
    
    def __init__(self, eval_freq=10000, n_eval_episodes=20, verbose=0, 
                 use_wandb=True, opponent_policy=None, update_opponent_freq=None,
                 base_env=None):
        super().__init__(verbose)
        self.eval_freq = eval_freq
        self.n_eval_episodes = n_eval_episodes
        self.use_wandb = use_wandb
        self.opponent_policy = opponent_policy
        self.update_opponent_freq = update_opponent_freq
        self.base_env = base_env
        self.last_opponent_update = 0
        
    def _on_step(self) -> bool:
        # Update opponent policy periodically during self-play
        if (self.update_opponent_freq and 
            isinstance(self.opponent_policy, MaskablePPO) and
            self.num_timesteps - self.last_opponent_update >= self.update_opponent_freq):
            
            if self.verbose > 0:
                print(f"\n{'='*60}")
                print(f"[Self-Play] Updating opponent at step {self.num_timesteps}")
            
            temp_path = "./models/temp_opponent.zip"
            self.model.save(temp_path)
            
            # Reload the opponent with the latest policy
            new_opponent = MaskablePPO.load(temp_path)
            self.opponent_policy = new_opponent
            
            # CRITICAL: Update in ALL environment instances
            # Try to access the training environment
            updated_count = 0
            
            # Method 1: Through self.model.env (the DummyVecEnv)
            try:
                vec_env = self.model.get_env()
                if hasattr(vec_env, 'envs'):
                    for env in vec_env.envs:
                        # Navigate through wrappers
                        current = env
                        while hasattr(current, 'env'):
                            if hasattr(current, 'opponent_policy'):
                                current.opponent_policy = new_opponent
                                updated_count += 1
                                break
                            current = current.env
                        # Check the final env too
                        if hasattr(current, 'opponent_policy'):
                            current.opponent_policy = new_opponent
                            updated_count += 1
            except Exception as e:
                print(f"  Warning: Could not update via model.env: {e}")
            
            # Method 2: Update base_env reference (for eval)
            if self.base_env:
                self.base_env.opponent_policy = new_opponent
                updated_count += 1
            
            self.last_opponent_update = self.num_timesteps
            
            if self.verbose > 0:
                print(f"  Updated opponent in {updated_count} environment(s)")
                print(f"  Next update at step {self.num_timesteps + self.update_opponent_freq}")
                print("="*60 + "\n")
        
        if "episode" in self.locals.get("infos", [{}])[0]:
            info = self.locals["infos"][0]["episode"]
            if self.use_wandb:
                wandb.log({
                    "episode/reward": info["r"],
                    "episode/length": info["l"],
                    "train/total_steps": self.num_timesteps,
                })
        
        if self.num_timesteps % self.eval_freq == 0:
            self._evaluate()
        
        return True
    
    def _evaluate(self):
        # CRITICAL: Use eval_mode=True so opponent plays deterministically (optimally)
        base_eval_env = PettingZooToGymWrapper(lambda: raw_env(), 
                                               opponent_policy=self.opponent_policy,
                                               eval_mode=True)
        
        # Use same reward shaping as training for consistency
        base_eval_env = RewardShapingWrapper(
            base_eval_env,
            card_waste_penalty=0.5,
            perfect_score_bonus=0.3,
            card_conservation_bonus=0.02
        )
        
        eval_env = ActionMasker(base_eval_env, lambda env: env.action_masks())
        
        wins = 0
        rewards = []
        lengths = []
        
        # Debug: Track opponent's performance
        opponent_wins = 0
        
        for ep in range(self.n_eval_episodes):
            obs, _ = eval_env.reset()
            done = False
            episode_reward = 0
            episode_length = 0
            
            while not done:
                action_masks = obs.get('action_mask', None)
                action, _ = self.model.predict(obs, action_masks=action_masks, 
                                              deterministic=True)
                obs, reward, terminated, truncated, _ = eval_env.step(action)
                done = terminated or truncated
                episode_reward += reward
                episode_length += 1
            
            rewards.append(episode_reward)
            lengths.append(episode_length)
            if episode_reward > 0:
                wins += 1
            elif episode_reward < 0:
                opponent_wins += 1
        
        eval_env.close()
        
        if self.use_wandb:
            wandb.log({
                "eval/win_rate": wins / self.n_eval_episodes,
                "eval/opponent_win_rate": opponent_wins / self.n_eval_episodes,
                "eval/mean_reward": np.mean(rewards),
                "eval/mean_length": np.mean(lengths),
                "eval/total_steps": self.num_timesteps,
            })
        
        if self.verbose > 0:
            print(f"\n{'='*50}")
            print(f"Evaluation at step {self.num_timesteps:,}")
            print(f"  Agent Win Rate: {wins/self.n_eval_episodes:.1%}")
            print(f"  Opponent Win Rate: {opponent_wins/self.n_eval_episodes:.1%}")
            print(f"  Draws: {(self.n_eval_episodes-wins-opponent_wins)/self.n_eval_episodes:.1%}")
            print(f"  Mean Reward: {np.mean(rewards):.3f}")
            print(f"  Mean Length: {np.mean(lengths):.1f}")
            
            # Warn if imbalanced
            if wins > 0.8 * self.n_eval_episodes:
                print(f"  ⚠️  Agent dominating - opponent may be too weak!")
            elif opponent_wins > 0.8 * self.n_eval_episodes:
                print(f"  ⚠️  Opponent dominating - agent may be too weak!")
            
            print(f"{'='*50}\n")


def train_agent(
    total_timesteps: int = 500_000,
    learning_rate: float = 3e-4,
    n_steps: int = 2048,
    batch_size: int = 64,
    gamma: float = 0.99,
    ent_coef: float = 0.01,
    use_wandb: bool = True,
    project_name: str = "pazaak-rl",
    run_name: Optional[str] = None,
    device: str = "auto",
    pretrained_path: Optional[str] = None,
    opponent_type: str = "random",
    opponent_model_path: Optional[str] = None,
):
    """Train Pazaak agent with curriculum learning support."""
    
    if use_wandb:
        wandb.init(
            project=project_name,
            name=run_name,
            config={
                "algorithm": "MaskablePPO",
                "total_timesteps": total_timesteps,
                "learning_rate": learning_rate,
                "opponent_type": opponent_type,
                "pretrained": pretrained_path is not None,
            },
            sync_tensorboard=True,
        )
    
    # Setup opponent
    opponent_policy = None
    if opponent_type == "heuristic":
        print("Using heuristic opponent")
        opponent_policy = HeuristicOpponent()
    elif opponent_type == "trained" and opponent_model_path:
        print(f"Loading opponent: {opponent_model_path}")
        opponent_policy = MaskablePPO.load(opponent_model_path)
    else:
        print("Using random opponent")
    
    # Create environment
    base_env = PettingZooToGymWrapper(lambda: raw_env(), opponent_policy=opponent_policy)
    
    # Add reward shaping to encourage better card management
    base_env = RewardShapingWrapper(
        base_env,
        card_waste_penalty=0.5,      # Penalty for wasteful card plays
        perfect_score_bonus=0.3,       # Bonus for hitting exactly 20
        card_conservation_bonus=0.02   # Bonus per card saved at round end
    )
    
    env = ActionMasker(base_env, lambda env: env.action_masks())
    
    # For self-play, update opponent periodically
    update_opponent_freq = None
    if opponent_type == "trained":
        update_opponent_freq = 20_000  # Update every 20k steps (was 50k, too slow)
        print(f"Self-play: opponent updates every {update_opponent_freq} steps")
    
    # Create or load model
    if pretrained_path:
        print(f"Loading pretrained model: {pretrained_path}")
        model = MaskablePPO.load(pretrained_path, env=env, device=device)
        model.learning_rate = learning_rate
    else:
        print(f"Creating new model on {device}")
        policy_kwargs = dict(
            features_extractor_class=PazaakFeaturesExtractor,
            features_extractor_kwargs=dict(),
        )
        model = MaskablePPO(
            MaskableActorCriticPolicy,
            env,
            policy_kwargs=policy_kwargs,
            learning_rate=learning_rate,
            n_steps=n_steps,
            batch_size=batch_size,
            gamma=gamma,
            ent_coef=ent_coef,
            verbose=1,
            tensorboard_log=f"./runs/{project_name}",
            device=device,
        )
    
    callback = WandbMonitorCallback(
        eval_freq=10_000,
        n_eval_episodes=20,
        verbose=1,
        use_wandb=use_wandb,
        opponent_policy=opponent_policy,
        update_opponent_freq=update_opponent_freq,
        base_env=base_env,  # For eval updates
    )
    
    print(f"\nTraining for {total_timesteps:,} steps...")
    print(f"Learning rate: {learning_rate}")
    print(f"Opponent: {opponent_type}\n")
    
    try:
        model.learn(total_timesteps=total_timesteps, callback=callback, progress_bar=True)
    except KeyboardInterrupt:
        print("\nTraining interrupted!")
    
    model_path = f"./models/pazaak_{opponent_type}_{total_timesteps}.zip"
    model.save(model_path)
    print(f"\nModel saved: {model_path}")
    
    if use_wandb:
        wandb.finish()
    
    return model


def play_against_agent(model_path: str, n_games: int = 5, render: bool = True):
    """Watch a trained agent play."""
    base_env = PettingZooToGymWrapper(
        lambda: raw_env(render_mode="human" if render else None),
        eval_mode=True
    )
    env = ActionMasker(base_env, lambda env: env.action_masks())
    model = MaskablePPO.load(model_path)
    
    wins = 0
    for game in range(n_games):
        print(f"\n{'='*50}")
        print(f"Game {game + 1}/{n_games}")
        print(f"{'='*50}")
        
        obs, _ = env.reset()
        done = False
        episode_reward = 0
        
        while not done:
            action_masks = obs.get('action_mask', None)
            action, _ = model.predict(obs, action_masks=action_masks, deterministic=True)
            obs, reward, terminated, truncated, _ = env.step(action)
            done = terminated or truncated
            episode_reward += reward
            if render:
                base_env.render()
        
        result = "WIN" if episode_reward > 0 else ("LOSS" if episode_reward < 0 else "DRAW")
        print(f"\nResult: {result} (Reward: {episode_reward:.2f})")
        if episode_reward > 0:
            wins += 1
    
    print(f"\n{'='*50}")
    print(f"Stats: {wins}/{n_games} wins ({wins/n_games:.1%})")
    print(f"{'='*50}")
    env.close()


if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["train", "play"], default="train")
    parser.add_argument("--timesteps", type=int, default=500_000)
    parser.add_argument("--model-path", type=str, default=None)
    parser.add_argument("--pretrained", type=str, default=None)
    parser.add_argument("--opponent", type=str, default="random",
                       choices=["random", "heuristic", "trained"])
    parser.add_argument("--opponent-model", type=str, default=None)
    parser.add_argument("--no-wandb", action="store_true")
    parser.add_argument("--device", type=str, default="cpu")
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--run-name", type=str, default=None)
    
    args = parser.parse_args()
    
    if args.mode == "train":
        train_agent(
            total_timesteps=args.timesteps,
            use_wandb=not args.no_wandb,
            device=args.device,
            pretrained_path=args.pretrained,
            opponent_type=args.opponent,
            opponent_model_path=args.opponent_model,
            learning_rate=args.lr,
            run_name=args.run_name,
        )
    else:
        if not args.model_path:
            print("Error: --model-path required for play mode")
            exit(1)
        play_against_agent(args.model_path, n_games=5, render=True)