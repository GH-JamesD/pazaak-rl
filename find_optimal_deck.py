"""
Fast optimal deck finder using adaptive sampling and parallel processing.

Speed optimizations:
1. Two-stage approach: quick screening → deep evaluation
2. Parallel environment execution
3. Early stopping for clearly bad decks

Usage:
    python find_optimal_deck_fast.py --model ./models/best_model.zip --jobs 8
"""

import numpy as np
from itertools import combinations_with_replacement
from collections import Counter
from sb3_contrib import MaskablePPO
from sb3_contrib.common.wrappers import ActionMasker
from pazaak_pettingzoo import raw_env
from main import PettingZooToGymWrapper
from tqdm import tqdm
import json
from multiprocessing import Pool, cpu_count
import scipy.stats as stats


class FastDeckEvaluator:
    """Fast deck evaluation with adaptive sampling."""
    
    def __init__(self, model_path):
        self.model_path = model_path
        self.model = MaskablePPO.load(model_path)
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
        unique_decks = [list(d) for d in unique_decks]
        
        return unique_decks
    
    def two_stage_search(self, stage1_trials=20, stage2_trials=200, 
                        top_k=50, opponent_model_path=None, n_jobs=1):
        """
        Two-stage adaptive search:
        Stage 1: Quick screening with few trials (20 games per deck)
        Stage 2: Deep evaluation of top candidates (200 games)
        
        This reduces total games from 1506×200=301k to 1506×20+50×200=40k games!
        (~7.5x speedup)
        """
        print(f"\n{'='*70}")
        print("TWO-STAGE ADAPTIVE SEARCH")
        print(f"{'='*70}")
        
        # Load opponent
        opponent_model = None
        if opponent_model_path:
            print(f"Loading opponent: {opponent_model_path}")
            opponent_model = MaskablePPO.load(opponent_model_path)
        
        decks = self.generate_valid_decks()
        
        print(f"\nStage 1: Quick screening")
        print(f"  Testing {len(decks)} decks with {stage1_trials} trials each")
        print(f"  Total games: {len(decks) * stage1_trials:,}")
        
        # Stage 1: Quick evaluation
        if n_jobs > 1:
            stage1_results = self._parallel_evaluate(
                decks, stage1_trials, opponent_model_path, n_jobs
            )
        else:
            stage1_results = []
            for deck in tqdm(decks, desc="Stage 1"):
                result = self.evaluate_deck(deck, stage1_trials, opponent_model)
                stage1_results.append(result)
        
        # Sort and select top K
        stage1_results.sort(key=lambda x: x['win_rate'], reverse=True)
        top_decks = [r['deck'] for r in stage1_results[:top_k]]
        
        print(f"\nStage 1 complete!")
        print(f"  Top deck win rate: {stage1_results[0]['win_rate']:.1%}")
        print(f"  Bottom deck win rate: {stage1_results[-1]['win_rate']:.1%}")
        print(f"  Median win rate: {stage1_results[len(stage1_results)//2]['win_rate']:.1%}")
        
        print(f"\nStage 2: Deep evaluation of top {top_k} decks")
        print(f"  Testing with {stage2_trials} trials each")
        print(f"  Total games: {top_k * stage2_trials:,}")
        
        # Stage 2: Deep evaluation
        if n_jobs > 1:
            stage2_results = self._parallel_evaluate(
                top_decks, stage2_trials, opponent_model_path, n_jobs
            )
        else:
            stage2_results = []
            for deck in tqdm(top_decks, desc="Stage 2"):
                result = self.evaluate_deck(deck, stage2_trials, opponent_model)
                stage2_results.append(result)
        
        stage2_results.sort(key=lambda x: x['win_rate'], reverse=True)
        
        total_games = len(decks) * stage1_trials + top_k * stage2_trials
        print(f"\nTotal games played: {total_games:,}")
        print(f"  vs full exhaustive: {len(decks) * stage2_trials:,} games")
        print(f"  Speedup: {(len(decks) * stage2_trials / total_games):.1f}x")
        
        return stage2_results, stage1_results
    
    def _parallel_evaluate(self, decks, n_trials, opponent_model_path, n_jobs):
        """Evaluate decks in parallel."""
        # Prepare arguments for parallel processing
        args = [(deck, n_trials, self.model_path, opponent_model_path) 
                for deck in decks]
        
        with Pool(processes=n_jobs) as pool:
            results = list(tqdm(
                pool.imap(_evaluate_deck_worker, args),
                total=len(args),
                desc="Parallel evaluation"
            ))
        
        return results
    
    def evaluate_deck(self, deck, n_trials=100, opponent_model=None):
        """Evaluate a single deck."""
        wins = 0
        rewards = []
        lengths = []
        
        for trial in range(n_trials):
            # Sample 4 cards from deck
            np.random.seed(trial)
            hand = list(np.random.choice(deck, size=4, replace=False))
            
            # Create environment
            env_with_hand = self._create_env_with_hand(hand, opponent_model)
            
            obs, _ = env_with_hand.reset(seed=trial)
            done = False
            episode_reward = 0
            episode_length = 0
            
            while not done:
                action_mask = obs.get('action_mask', None)
                action, _ = self.model.predict(obs, action_masks=action_mask, 
                                              deterministic=True)
                obs, reward, terminated, truncated, _ = env_with_hand.step(action)
                done = terminated or truncated
                episode_reward += reward
                episode_length += 1
            
            rewards.append(episode_reward)
            lengths.append(episode_length)
            if episode_reward > 0:
                wins += 1
            
            env_with_hand.close()
        
        return {
            'deck': deck,
            'win_rate': wins / n_trials,
            'mean_reward': np.mean(rewards),
            'std_reward': np.std(rewards),
            'mean_length': np.mean(lengths),
            'wins': wins,
            'trials': n_trials
        }
    
    def _create_env_with_hand(self, fixed_hand, opponent_model):
        """Create environment with fixed hand for player_0."""
        
        class FixedHandEnv(raw_env):
            def __init__(self, fixed_hand_cards, *args, **kwargs):
                super().__init__(*args, **kwargs)
                self.fixed_hand_cards = fixed_hand_cards
            
            def reset(self, seed=None, options=None):
                super().reset(seed=seed, options=options)
                self.players[0].hand = self.fixed_hand_cards.copy()
                deck = np.arange(18)
                self.players[1].hand = self.np_random.choice(deck, 4, replace=False).tolist()
        
        base_env = PettingZooToGymWrapper(
            lambda: FixedHandEnv(fixed_hand),
            opponent_policy=opponent_model,
            eval_mode=True
        )
        return ActionMasker(base_env, lambda e: e.action_masks())
    
    def _card_name(self, card_id):
        """Convert card ID to readable name."""
        val = (card_id % 6) + 1
        return f"±{val}"
    
    def print_results(self, results, top_n=10):
        """Print best decks with statistical tiers."""
        print("\n" + "="*70)
        print(f"TOP {top_n} DECKS (Deep Evaluation)")
        print("="*70)
        
        # Calculate which decks are statistically indistinguishable from #1
        best_wr = results[0]['win_rate']
        best_se = results[0]['std_reward'] / np.sqrt(results[0]['trials'])
        
        tier1_decks = []
        
        for i, result in enumerate(results[:top_n], 1):
            deck = result['deck']
            deck_counter = Counter(deck)
            deck_str = ', '.join([f"{self._card_name(c)}×{deck_counter[c]}" 
                                 for c in sorted(set(deck))])
            
            # Calculate if this deck is statistically different from #1
            se = result['std_reward'] / np.sqrt(result['trials'])
            # Two-sample z-test (approximation)
            z_score = (best_wr - result['win_rate']) / np.sqrt(best_se**2 + se**2)
            p_value = 2 * (1 - stats.norm.cdf(abs(z_score)))
            
            is_tier1 = p_value > 0.05  # Not significantly different at 95% confidence
            if is_tier1:
                tier1_decks.append(i)
                tier_marker = "⭐ TIER 1"
            else:
                tier_marker = ""
            
            print(f"\n#{i}. [{deck_str}] {tier_marker}")
            print(f"    Win Rate: {result['win_rate']:.1%} ({result['wins']}/{result['trials']})")
            print(f"    Mean Reward: {result['mean_reward']:.3f} ± {result['std_reward']:.3f}")
            print(f"    95% CI: ±{1.96 * se:.3f}")
            if i > 1:
                print(f"    Difference from #1: {best_wr - result['win_rate']:.2%} (p={p_value:.3f})")
        
        print("\n" + "="*70)
        print(f"TIER 1 SUMMARY")
        print("="*70)
        print(f"  {len(tier1_decks)} decks are statistically indistinguishable from #1")
        print(f"  (Cannot reject null hypothesis at p<0.05)")
        print(f"  Tier 1 decks: {tier1_decks}")
        print(f"\n  → Choose any Tier 1 deck - differences are likely just noise!")
        
        # Pattern analysis
        print("\n" + "="*70)
        print("PATTERN ANALYSIS (Top 10 Decks)")
        print("="*70)
        
        top_10 = results[:top_n]
        card_totals = Counter()
        for r in top_10:
            card_totals.update(r['deck'])
        
        print("\nMost common cards in top decks:")
        for card_id, count in card_totals.most_common():
            avg = count / len(top_10)
            print(f"  {self._card_name(card_id)}: {avg:.1f} copies/deck average")
        
        # Tier 1 analysis
        if tier1_decks:
            print(f"\nCard composition in Tier 1 decks ({len(tier1_decks)} decks):")
            tier1_card_totals = Counter()
            for idx in tier1_decks:
                tier1_card_totals.update(results[idx-1]['deck'])
            
            for card_id, count in tier1_card_totals.most_common():
                avg = count / len(tier1_decks)
                print(f"  {self._card_name(card_id)}: {avg:.1f} copies/deck average")
    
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
        print(f"\nResults saved to: {filename}")
    
    def print_results(self, results, top_n=10):
        """Print best decks."""
        print("\n" + "="*70)
        print(f"TOP {top_n} DECKS")
        print("="*70)
        
        for i, result in enumerate(results[:top_n], 1):
            deck = result['deck']
            deck_counter = Counter(deck)
            deck_str = ', '.join([f"{self._card_name(c)}×{deck_counter[c]}" 
                                 for c in sorted(set(deck))])
            
            print(f"\n#{i}. [{deck_str}]")
            print(f"    Win Rate: {result['win_rate']:.1%} ({result['wins']}/{result['trials']})")
            print(f"    Mean Reward: {result['mean_reward']:.3f} ± {result['std_reward']:.3f}")
            
            # 95% confidence interval
            se = result['std_reward'] / np.sqrt(result['trials'])
            ci_lower = result['mean_reward'] - 1.96 * se
            ci_upper = result['mean_reward'] + 1.96 * se
            print(f"    95% CI: [{ci_lower:.3f}, {ci_upper:.3f}]")
        
        # Pattern analysis
        print("\n" + "="*70)
        print("PATTERN ANALYSIS (Top 10 Decks)")
        print("="*70)
        
        top_10 = results[:10]
        card_totals = Counter()
        for r in top_10:
            card_totals.update(r['deck'])
        
        print("\nMost common cards in top decks:")
        for card_id, count in card_totals.most_common():
            avg = count / 10
            print(f"  {self._card_name(card_id)}: {avg:.1f} copies/deck average")
        
        # Check if top decks are statistically different
        if len(results) > 1:
            top_wr = results[0]['win_rate']
            second_wr = results[1]['win_rate']
            diff = top_wr - second_wr
            print(f"\nWin rate difference (1st vs 2nd): {diff:.1%}")
            if diff < 0.02:
                print("  ⚠️  Top decks are very close - differences may not be significant")
            else:
                print("  ✅ Clear winner identified")
    
    def save_results(self, results, filename):
        """Save results to JSON."""
        serializable = []
        for r in results:
            deck_counter = Counter(r['deck'])
            serializable.append({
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
        print(f"\nResults saved to: {filename}")


def _evaluate_deck_worker(args):
    """Worker function for parallel processing."""
    deck, n_trials, model_path, opponent_model_path = args
    
    # CRITICAL: Force CPU in workers to avoid CUDA multiprocessing issues
    import torch
    torch.set_num_threads(1)  # Prevent thread conflicts
    
    model = MaskablePPO.load(model_path, device='cpu')
    opponent_model = None
    if opponent_model_path:
        opponent_model = MaskablePPO.load(opponent_model_path, device='cpu')
    
    wins = 0
    rewards = []
    
    for trial in range(n_trials):
        np.random.seed(trial)
        hand = list(np.random.choice(deck, size=4, replace=False))
        
        class FixedHandEnv(raw_env):
            def __init__(self, fixed_hand_cards, *args, **kwargs):
                super().__init__(*args, **kwargs)
                self.fixed_hand_cards = fixed_hand_cards
            
            def reset(self, seed=None, options=None):
                super().reset(seed=seed, options=options)
                self.players[0].hand = self.fixed_hand_cards.copy()
                deck = np.arange(18)
                self.players[1].hand = self.np_random.choice(deck, 4, replace=False).tolist()
        
        base_env = PettingZooToGymWrapper(
            lambda: FixedHandEnv(hand),
            opponent_policy=opponent_model,
            eval_mode=True
        )
        env = ActionMasker(base_env, lambda e: e.action_masks())
        
        obs, _ = env.reset(seed=trial)
        done = False
        episode_reward = 0
        
        while not done:
            action_mask = obs.get('action_mask', None)
            action, _ = model.predict(obs, action_masks=action_mask, deterministic=True)
            obs, reward, terminated, truncated, _ = env.step(action)
            done = terminated or truncated
            episode_reward += reward
        
        rewards.append(episode_reward)
        if episode_reward > 0:
            wins += 1
        
        env.close()
    
    return {
        'deck': deck,
        'win_rate': wins / n_trials,
        'mean_reward': np.mean(rewards),
        'std_reward': np.std(rewards),
        'wins': wins,
        'trials': n_trials
    }


def main():
    import argparse
    
    parser = argparse.ArgumentParser()
    parser.add_argument('--model', required=True, help='Trained model path')
    parser.add_argument('--stage1-trials', type=int, default=20,
                       help='Trials in screening stage')
    parser.add_argument('--stage2-trials', type=int, default=200,
                       help='Trials in deep evaluation stage')
    parser.add_argument('--top-k', type=int, default=50,
                       help='Number of top decks to deeply evaluate')
    parser.add_argument('--opponent-model', default=None,
                       help='Opponent model path')
    parser.add_argument('--jobs', type=int, default=1,
                       help='Number of parallel jobs (recommend: CPU cores)')
    parser.add_argument('--output', default='deck_rankings.json')
    
    args = parser.parse_args()
    
    if args.jobs == -1:
        args.jobs = cpu_count()
    
    print("="*70)
    print("FAST PAZAAK DECK OPTIMIZER")
    print("="*70)
    print(f"Model: {args.model}")
    print(f"Parallel jobs: {args.jobs}")
    print(f"Strategy: Two-stage adaptive search")
    
    evaluator = FastDeckEvaluator(args.model)
    
    # Run two-stage search
    stage2_results, stage1_results = evaluator.two_stage_search(
        stage1_trials=args.stage1_trials,
        stage2_trials=args.stage2_trials,
        top_k=args.top_k,
        opponent_model_path=args.opponent_model,
        n_jobs=args.jobs
    )
    
    # CRITICAL: Save results IMMEDIATELY before printing (in case printing fails)
    print("\nSaving results...")
    evaluator.save_results(stage2_results, args.output)
    
    # Also save stage1 results as backup
    evaluator.save_results(stage1_results, args.output.replace('.json', '_stage1.json'))
    
    # Now print (if this fails, results are already saved!)
    try:
        evaluator.print_results(stage2_results, top_n=15)
    except Exception as e:
        print(f"\n⚠️  Error printing results: {e}")
        print(f"But don't worry - results are saved to {args.output}!")
    
    # Calculate time savings
    full_search_games = len(stage1_results) * args.stage2_trials
    actual_games = len(stage1_results) * args.stage1_trials + args.top_k * args.stage2_trials
    speedup = full_search_games / actual_games
    
    print(f"\n{'='*70}")
    print("EFFICIENCY SUMMARY")
    print(f"{'='*70}")
    print(f"Games played: {actual_games:,}")
    print(f"Full exhaustive would be: {full_search_games:,}")
    print(f"Speedup: {speedup:.1f}x faster")


if __name__ == "__main__":
    main()