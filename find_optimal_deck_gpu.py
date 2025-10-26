"""
GPU-accelerated deck optimizer using vectorized environments.

Strategy: Run many environments in parallel and batch GPU inference.

Usage:
    python find_optimal_deck_gpu.py --model ./models/best.zip --batch-size 256
"""

import warnings
warnings.filterwarnings('ignore', category=UserWarning, module='pydantic')

import numpy as np
from itertools import combinations_with_replacement
from collections import Counter
from sb3_contrib import MaskablePPO
from sb3_contrib.common.wrappers import ActionMasker
from stable_baselines3.common.vec_env import DummyVecEnv, SubprocVecEnv
from pazaak_pettingzoo import raw_env
from main import PettingZooToGymWrapper
from tqdm import tqdm
import json
import torch


class VectorizedDeckEvaluator:
    """Evaluate decks using vectorized environments for GPU acceleration."""
    
    def __init__(self, model_path, device='cuda'):
        self.model_path = model_path
        self.device = device
        # Load model to GPU once
        self.model = MaskablePPO.load(model_path, device=device)
        self.plusminus_cards = list(range(12, 18))
        
    def generate_valid_decks(self, max_duplicates=4):
        """Generate all valid 10-card decks."""
        all_combos = combinations_with_replacement(self.plusminus_cards, 10)
        valid_decks = []
        
        for deck in all_combos:
            counts = Counter(deck)
            if all(count <= max_duplicates for count in counts.values()):
                valid_decks.append(sorted(deck))
        
        unique_decks = list(set(tuple(d) for d in valid_decks))
        return [list(d) for d in unique_decks]
    
    def evaluate_deck_batch(self, deck, n_trials=500, batch_size=64, 
                           opponent_model=None, use_multiprocess=True):
        """
        Evaluate a deck using batched vectorized environments.
        
        Args:
            use_multiprocess: If True, use SubprocVecEnv (parallel CPU + GPU batch)
                             If False, use DummyVecEnv (sequential CPU + GPU batch)
        """
        wins = 0
        rewards = []
        
        # Process trials in batches
        n_batches = (n_trials + batch_size - 1) // batch_size
        
        for batch_idx in range(n_batches):
            batch_start = batch_idx * batch_size
            batch_end = min(batch_start + batch_size, n_trials)
            current_batch_size = batch_end - batch_start
            
            # Create environment factories
            def make_env(trial_seed, deck_to_use):
                def _init():
                    # Sample hand from deck
                    np.random.seed(trial_seed)
                    hand = list(np.random.choice(deck_to_use, size=4, replace=False))
                    
                    class FixedHandEnv(raw_env):
                        def __init__(self, fh, *args, **kwargs):
                            super().__init__(*args, **kwargs)
                            self.fixed_hand_cards = fh
                        
                        def reset(self, seed=None, options=None):
                            super().reset(seed=seed, options=options)
                            self.players[0].hand = self.fixed_hand_cards.copy()
                            deck_cards = np.arange(18)
                            self.players[1].hand = self.np_random.choice(
                                deck_cards, 4, replace=False
                            ).tolist()
                    
                    base_env = PettingZooToGymWrapper(
                        lambda: FixedHandEnv(hand),
                        opponent_policy=opponent_model,
                        eval_mode=True
                    )
                    return ActionMasker(base_env, lambda e: e.action_masks())
                return _init
            
            # Create vectorized environment
            env_fns = [make_env(batch_start + i, deck) 
                      for i in range(current_batch_size)]
            
            # Use SubprocVecEnv for parallel CPU + GPU, or DummyVecEnv for sequential
            if use_multiprocess and current_batch_size > 4:
                vec_env = SubprocVecEnv(env_fns, start_method='spawn')
            else:
                vec_env = DummyVecEnv(env_fns)
            
            # Reset all environments
            obs = vec_env.reset()
            dones = np.zeros(current_batch_size, dtype=bool)
            batch_rewards = np.zeros(current_batch_size)
            
            # Run until all done
            max_steps = 100
            step_count = 0
            while not dones.all() and step_count < max_steps:
                # Batched GPU prediction
                actions, _ = self.model.predict(obs, deterministic=True)
                obs, step_rewards, step_dones, infos = vec_env.step(actions)
                
                # Update rewards for active environments
                for i in range(current_batch_size):
                    if not dones[i]:
                        batch_rewards[i] += step_rewards[i]
                        if step_dones[i]:
                            dones[i] = True
                
                step_count += 1
            
            # Collect results
            for reward in batch_rewards:
                rewards.append(reward)
                if reward > 0:
                    wins += 1
            
            vec_env.close()
        
        return {
            'deck': deck,
            'win_rate': wins / n_trials,
            'mean_reward': np.mean(rewards),
            'std_reward': np.std(rewards),
            'wins': wins,
            'trials': n_trials
        }
    
    def optimized_search(self, stage1_trials=100, stage2_trials=500, 
                        top_k=50, batch_size=128, opponent_model_path=None,
                        use_multiprocess=True):
        """GPU-optimized two-stage search with batched evaluation."""
        print(f"\n{'='*70}")
        print("GPU-OPTIMIZED SEARCH")
        print(f"{'='*70}")
        
        # Load opponent
        opponent_model = None
        if opponent_model_path:
            print(f"Loading opponent: {opponent_model_path}")
            opponent_model = MaskablePPO.load(opponent_model_path, device=self.device)
        
        decks = self.generate_valid_decks()
        
        print(f"\nDevice: {self.device}")
        print(f"Batch size: {batch_size}")
        print(f"Multiprocess: {use_multiprocess}")
        print(f"\nStage 1: Quick screening")
        print(f"  Decks: {len(decks)}")
        print(f"  Trials per deck: {stage1_trials}")
        print(f"  Total games: {len(decks) * stage1_trials:,}")
        
        # Stage 1
        stage1_results = []
        for deck in tqdm(decks, desc="Stage 1"):
            result = self.evaluate_deck_batch(
                deck, n_trials=stage1_trials, batch_size=batch_size,
                opponent_model=opponent_model, use_multiprocess=use_multiprocess
            )
            stage1_results.append(result)
            
            # Save checkpoint every 100 decks
            if len(stage1_results) % 100 == 0:
                self._save_checkpoint(stage1_results, 'checkpoint_stage1.json')
        
        # Sort and select top K
        stage1_results.sort(key=lambda x: x['win_rate'], reverse=True)
        top_decks = [r['deck'] for r in stage1_results[:top_k]]
        
        print(f"\nStage 1 complete!")
        print(f"  Best: {stage1_results[0]['win_rate']:.1%}")
        print(f"  Median: {stage1_results[len(stage1_results)//2]['win_rate']:.1%}")
        print(f"  Worst: {stage1_results[-1]['win_rate']:.1%}")
        
        print(f"\nStage 2: Deep evaluation")
        print(f"  Top decks: {top_k}")
        print(f"  Trials per deck: {stage2_trials}")
        print(f"  Total games: {top_k * stage2_trials:,}")
        
        # Stage 2
        stage2_results = []
        for deck in tqdm(top_decks, desc="Stage 2"):
            result = self.evaluate_deck_batch(
                deck, n_trials=stage2_trials, batch_size=batch_size,
                opponent_model=opponent_model, use_multiprocess=use_multiprocess
            )
            stage2_results.append(result)
            
            # Save checkpoint
            if len(stage2_results) % 50 == 0:
                self._save_checkpoint(stage2_results, 'checkpoint_stage2.json')
        
        stage2_results.sort(key=lambda x: x['win_rate'], reverse=True)
        
        total_games = len(decks) * stage1_trials + top_k * stage2_trials
        print(f"\nSearch complete! Total games: {total_games:,}")
        
        return stage2_results, stage1_results
    
    def _card_name(self, card_id):
        """Convert card ID to readable name."""
        val = (card_id % 6) + 1
        return f"±{val}"
    
    def _save_checkpoint(self, results, filename):
        """Save intermediate checkpoint."""
        try:
            self.save_results(results, filename)
        except:
            pass  # Don't let checkpoint saving crash the run
    
    def print_results(self, results, top_n=15):
        """Print results with statistical analysis."""
        print("\n" + "="*70)
        print(f"TOP {top_n} DECKS")
        print("="*70)
        
        for i, result in enumerate(results[:top_n], 1):
            deck = result['deck']
            deck_counter = Counter(deck)
            deck_str = ', '.join([f"{self._card_name(c)}×{deck_counter[c]}" 
                                 for c in sorted(set(deck))])
            
            se = result['std_reward'] / np.sqrt(result['trials'])
            
            print(f"\n#{i}. [{deck_str}]")
            print(f"    Win Rate: {result['win_rate']:.2%} ({result['wins']}/{result['trials']})")
            print(f"    Mean Reward: {result['mean_reward']:.3f} ± {result['std_reward']:.3f}")
            print(f"    95% CI: ±{1.96 * se:.3f}")
        
        # Find tier 1 (within 3% of best)
        print("\n" + "="*70)
        print("STATISTICAL TIERS")
        print("="*70)
        
        tier1_indices = []
        best_wr = results[0]['win_rate']
        
        for i, r in enumerate(results[:top_n], 1):
            wr_diff = best_wr - r['win_rate']
            if wr_diff < 0.03:  # Within 3%
                tier1_indices.append(i)
        
        print(f"  Tier 1 (within 3% of best): {len(tier1_indices)} decks")
        print(f"  Tier 1 decks: {tier1_indices}")
        print(f"  → Choose any Tier 1 deck - differences likely just noise\n")
        
        # Pattern analysis
        print("="*70)
        print("CARD PATTERNS IN TOP 10")
        print("="*70)
        
        card_totals = Counter()
        for r in results[:10]:
            card_totals.update(r['deck'])
        
        print()
        for card_id, count in card_totals.most_common():
            avg = count / 10
            bar = '█' * int(avg)
            print(f"  {self._card_name(card_id)}: {bar} {avg:.1f} avg copies")
    
    def save_results(self, results, filename):
        """Save results to JSON."""
        serializable = []
        for r in results:
            deck_counter = Counter(r['deck'])
            serializable.append({
                'rank': len(serializable) + 1,
                'deck_composition': {self._card_name(c): deck_counter[c] 
                                    for c in sorted(set(r['deck']))},
                'deck_ids': r['deck'],
                'win_rate': float(r['win_rate']),
                'mean_reward': float(r['mean_reward']),
                'std_reward': float(r['std_reward']),
                'wins': r['wins'],
                'trials': r['trials'],
            })
        
        with open(filename, 'w') as f:
            json.dump(serializable, f, indent=2)
        print(f"\n✅ Saved {len(serializable)} results to {filename}")


def main():
    import argparse
    
    parser = argparse.ArgumentParser()
    parser.add_argument('--model', required=True, help='Trained model path')
    parser.add_argument('--stage1-trials', type=int, default=100)
    parser.add_argument('--stage2-trials', type=int, default=500)
    parser.add_argument('--top-k', type=int, default=50)
    parser.add_argument('--batch-size', type=int, default=128,
                       help='Batch size for vectorized environments')
    parser.add_argument('--opponent-model', default=None)
    parser.add_argument('--device', type=str, default='cuda',
                       choices=['cuda', 'cpu'])
    parser.add_argument('--multiprocess', action='store_true',
                       help='Use SubprocVecEnv for parallel CPU processing')
    parser.add_argument('--output', default='deck_rankings_gpu.json')
    
    args = parser.parse_args()
    
    print("="*70)
    print("GPU-OPTIMIZED DECK FINDER")
    print("="*70)
    print(f"Model: {args.model}")
    print(f"Device: {args.device}")
    print(f"Batch size: {args.batch_size}")
    
    evaluator = VectorizedDeckEvaluator(args.model, device=args.device)
    
    # Run search
    try:
        stage2_results, stage1_results = evaluator.optimized_search(
            stage1_trials=args.stage1_trials,
            stage2_trials=args.stage2_trials,
            top_k=args.top_k,
            batch_size=args.batch_size,
            opponent_model_path=args.opponent_model,
            use_multiprocess=args.multiprocess  # Pass the flag!
        )
        
        # Save FIRST (before printing in case it fails)
        print("\n" + "="*70)
        print("SAVING RESULTS")
        print("="*70)
        evaluator.save_results(stage2_results, args.output)
        evaluator.save_results(stage1_results, args.output.replace('.json', '_stage1.json'))
        
        # Now print
        evaluator.print_results(stage2_results, top_n=20)
        
        # Summary
        total_games = len(stage1_results) * args.stage1_trials + args.top_k * args.stage2_trials
        full_games = len(stage1_results) * args.stage2_trials
        
        print("\n" + "="*70)
        print("EFFICIENCY SUMMARY")
        print("="*70)
        print(f"Total games played: {total_games:,}")
        print(f"Full exhaustive search: {full_games:,}")
        print(f"Speedup: {full_games/total_games:.1f}x")
        print(f"GPU batching: {args.batch_size} parallel games")
        
    except KeyboardInterrupt:
        print("\n\n⚠️  Search interrupted! Saving partial results...")
        # Try to save whatever we have
        try:
            if 'stage1_results' in locals():
                evaluator.save_results(stage1_results, 'partial_stage1.json')
                print("Saved Stage 1 partial results to partial_stage1.json")
            if 'stage2_results' in locals():
                evaluator.save_results(stage2_results, 'partial_stage2.json')
                print("Saved Stage 2 partial results to partial_stage2.json")
        except:
            print("Could not save partial results")
    
    print("\n" + "="*70)
    print("ANALYSIS COMPLETE!")
    print("="*70)


if __name__ == "__main__":
    main()