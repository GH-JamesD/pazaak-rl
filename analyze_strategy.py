"""
Pazaak Strategy Analyzer - Analyze how trained agents play

Usage:
    python analyze_strategy.py --model ./models/pazaak_trained_500000.zip --games 100
"""

import numpy as np
import matplotlib.pyplot as plt
from collections import defaultdict
from sb3_contrib import MaskablePPO
from pazaak_pettingzoo import raw_env
from sb3_contrib.common.wrappers import ActionMasker
from main import PettingZooToGymWrapper
import json


class StrategyAnalyzer:
    """Analyze agent decision-making patterns."""
    
    def __init__(self, model_path):
        self.model = MaskablePPO.load(model_path)
        self.decisions = []
        
    def analyze_games(self, n_games=100, opponent_type="random", opponent_path=None):
        """Run games and collect decision data."""
        print(f"Analyzing {n_games} games...")
        
        # Setup opponent
        opponent_policy = None
        if opponent_type == "trained" and opponent_path:
            opponent_policy = MaskablePPO.load(opponent_path)
        
        for game_idx in range(n_games):
            # Create fresh environment
            base_env = PettingZooToGymWrapper(
                lambda: raw_env(),
                opponent_policy=opponent_policy,
                eval_mode=True
            )
            env = ActionMasker(base_env, lambda e: e.action_masks())
            
            obs, _ = env.reset(seed=game_idx)
            done = False
            step = 0
            
            while not done:
                action_mask = obs.get('action_mask', None)
                action, _ = self.model.predict(obs, action_masks=action_mask, 
                                               deterministic=True)
                
                # Record decision context
                decision = self._extract_decision_info(obs, action, step)
                self.decisions.append(decision)
                
                obs, reward, terminated, truncated, _ = env.step(action)
                done = terminated or truncated
                step += 1
            
            if (game_idx + 1) % 10 == 0:
                print(f"  Analyzed {game_idx + 1}/{n_games} games...")
        
        print(f"\nCollected {len(self.decisions)} decisions")
        return self.decisions
    
    def _extract_decision_info(self, obs, action, step):
        """Extract relevant information from a decision."""
        my_score = obs['player_0_round_score'][0]
        opp_score = obs['player_1_round_score'][0]
        my_wins = np.argmax(obs['player_0_round_wins'])
        opp_wins = np.argmax(obs['player_1_round_wins'])
        cards_left = obs['player_0_cards_remaining'][0]
        
        # Decode action type
        action_type = self._decode_action_type(action)
        
        # Check if opponent has stood
        opp_status = obs['player_1_status']
        opp_stood = opp_status[1] == 1  # Index 1 is "stand"
        
        return {
            'step': step,
            'my_score': my_score,
            'opp_score': opp_score,
            'my_wins': my_wins,
            'opp_wins': opp_wins,
            'cards_left': cards_left,
            'opp_stood': opp_stood,
            'action': action,
            'action_type': action_type,
        }
    
    def _decode_action_type(self, action):
        """Decode action into human-readable type."""
        if action == 0:
            return 'end_turn'
        elif action == 1:
            return 'stand'
        else:
            slot = (action - 2) // 4
            offset = (action - 2) % 4
            sign = '+' if offset in (0, 2) else '-'
            card_action = 'play_card'
            return f'{card_action}_{sign}'
    
    def generate_report(self):
        """Generate comprehensive strategy report."""
        print("\n" + "="*60)
        print("STRATEGY ANALYSIS REPORT")
        print("="*60)
        
        self._analyze_standing_threshold()
        self._analyze_card_usage()
        self._analyze_risk_taking()
        self._analyze_score_distribution()
        self._analyze_situational_strategy()
        
    def _analyze_standing_threshold(self):
        """Analyze when the agent chooses to stand."""
        print("\n--- Standing Threshold Analysis ---")
        
        stand_decisions = [d for d in self.decisions if d['action_type'] == 'stand']
        
        if len(stand_decisions) == 0:
            print("  No stand decisions found!")
            return
        
        stand_scores = [d['my_score'] for d in stand_decisions]
        
        print(f"  Total stand decisions: {len(stand_decisions)}")
        print(f"  Mean standing score: {np.mean(stand_scores):.1f}")
        print(f"  Median standing score: {np.median(stand_scores):.0f}")
        print(f"  Min/Max standing score: {min(stand_scores)}/{max(stand_scores)}")
        
        # Distribution of standing scores
        score_bins = defaultdict(int)
        for score in stand_scores:
            bin_key = (score // 5) * 5  # Group by 5s
            score_bins[bin_key] += 1
        
        print("\n  Standing score distribution:")
        for score_range in sorted(score_bins.keys()):
            count = score_bins[score_range]
            pct = 100 * count / len(stand_decisions)
            bar = '█' * int(pct / 2)
            print(f"    {score_range:2d}-{score_range+4:2d}: {bar} {pct:5.1f}% ({count})")
    
    def _analyze_card_usage(self):
        """Analyze when and how the agent uses cards."""
        print("\n--- Card Usage Analysis ---")
        
        card_plays = [d for d in self.decisions 
                     if 'play_card' in d['action_type']]
        total_decisions = len(self.decisions)
        
        print(f"  Card play rate: {100*len(card_plays)/total_decisions:.1f}% "
              f"({len(card_plays)}/{total_decisions} decisions)")
        
        # Positive vs negative card usage
        positive_plays = [d for d in card_plays if '+' in d['action_type']]
        negative_plays = [d for d in card_plays if '-' in d['action_type']]
        
        print(f"  Positive cards: {len(positive_plays)} ({100*len(positive_plays)/len(card_plays):.0f}%)")
        print(f"  Negative cards: {len(negative_plays)} ({100*len(negative_plays)/len(card_plays):.0f}%)")
        
        # When are cards used? (by score)
        print("\n  Card usage by current score:")
        for score_threshold in [0, 5, 10, 15, 20]:
            cards_at_score = [d for d in card_plays 
                            if score_threshold <= d['my_score'] < score_threshold + 5]
            if len(cards_at_score) > 0:
                pos = len([d for d in cards_at_score if '+' in d['action_type']])
                neg = len([d for d in cards_at_score if '-' in d['action_type']])
                print(f"    Score {score_threshold:2d}-{score_threshold+4:2d}: "
                      f"{len(cards_at_score):3d} cards (+ {pos:2d}, - {neg:2d})")
        
        # Card usage when ahead/behind in rounds
        if len(card_plays) > 0:
            ahead = [d for d in card_plays if d['my_wins'] > d['opp_wins']]
            behind = [d for d in card_plays if d['my_wins'] < d['opp_wins']]
            tied = [d for d in card_plays if d['my_wins'] == d['opp_wins']]
            
            print("\n  Card usage by round score:")
            print(f"    When ahead: {len(ahead)} cards ({100*len(ahead)/len(card_plays):.0f}%)")
            print(f"    When tied:  {len(tied)} cards ({100*len(tied)/len(card_plays):.0f}%)")
            print(f"    When behind: {len(behind)} cards ({100*len(behind)/len(card_plays):.0f}%)")
    
    def _analyze_risk_taking(self):
        """Analyze risk-taking behavior."""
        print("\n--- Risk-Taking Analysis ---")
        
        # Decisions when score is 17+ (risky to draw)
        risky_situations = [d for d in self.decisions if d['my_score'] >= 17]
        
        if len(risky_situations) == 0:
            print("  No risky situations found!")
            return
        
        risky_end_turns = [d for d in risky_situations if d['action_type'] == 'end_turn']
        risky_stands = [d for d in risky_situations if d['action_type'] == 'stand']
        risky_cards = [d for d in risky_situations if 'play_card' in d['action_type']]
        
        print(f"  Decisions at score 17+: {len(risky_situations)}")
        print(f"    End turn (risky!): {len(risky_end_turns)} ({100*len(risky_end_turns)/len(risky_situations):.1f}%)")
        print(f"    Stand (safe): {len(risky_stands)} ({100*len(risky_stands)/len(risky_situations):.1f}%)")
        print(f"    Play card: {len(risky_cards)} ({100*len(risky_cards)/len(risky_situations):.1f}%)")
        
        # Risk-taking when ahead vs behind
        risky_ahead = [d for d in risky_end_turns if d['my_wins'] > d['opp_wins']]
        risky_behind = [d for d in risky_end_turns if d['my_wins'] < d['opp_wins']]
        
        if len(risky_end_turns) > 0:
            print(f"\n  Risky draws when ahead in rounds: {len(risky_ahead)} "
                  f"({100*len(risky_ahead)/len(risky_end_turns):.0f}%)")
            print(f"  Risky draws when behind in rounds: {len(risky_behind)} "
                  f"({100*len(risky_behind)/len(risky_end_turns):.0f}%)")
    
    def _analyze_score_distribution(self):
        """Analyze what scores the agent achieves."""
        print("\n--- Score Achievement Analysis ---")
        
        # Get final scores (when agent stands)
        final_scores = [d['my_score'] for d in self.decisions 
                       if d['action_type'] == 'stand']
        
        if len(final_scores) == 0:
            print("  No final scores found!")
            return
        
        print(f"  Average final score: {np.mean(final_scores):.1f}")
        print(f"  Scores 20: {len([s for s in final_scores if s == 20])} "
              f"({100*len([s for s in final_scores if s == 20])/len(final_scores):.1f}%)")
        print(f"  Scores 18-19: {len([s for s in final_scores if 18 <= s <= 19])} "
              f"({100*len([s for s in final_scores if 18 <= s <= 19])/len(final_scores):.1f}%)")
        print(f"  Scores 15-17: {len([s for s in final_scores if 15 <= s <= 17])} "
              f"({100*len([s for s in final_scores if 15 <= s <= 17])/len(final_scores):.1f}%)")
        print(f"  Scores <15: {len([s for s in final_scores if s < 15])} "
              f"({100*len([s for s in final_scores if s < 15])/len(final_scores):.1f}%)")
    
    def _analyze_situational_strategy(self):
        """Analyze strategy in specific situations."""
        print("\n--- Situational Strategy ---")
        
        # When opponent has stood
        opp_stood_decisions = [d for d in self.decisions if d['opp_stood']]
        
        if len(opp_stood_decisions) > 0:
            print(f"\n  Decisions when opponent stood: {len(opp_stood_decisions)}")
            
            # Do they play more aggressively?
            end_turns = len([d for d in opp_stood_decisions 
                           if d['action_type'] == 'end_turn'])
            stands = len([d for d in opp_stood_decisions 
                        if d['action_type'] == 'stand'])
            cards = len([d for d in opp_stood_decisions 
                       if 'play_card' in d['action_type']])
            
            print(f"    End turn: {100*end_turns/len(opp_stood_decisions):.1f}%")
            print(f"    Stand: {100*stands/len(opp_stood_decisions):.1f}%")
            print(f"    Play card: {100*cards/len(opp_stood_decisions):.1f}%")
        
        # Card conservation vs usage
        print("\n  Card conservation:")
        for cards_remaining in [4, 3, 2, 1, 0]:
            with_n_cards = [d for d in self.decisions 
                          if d['cards_left'] == cards_remaining]
            if len(with_n_cards) > 0:
                card_plays = len([d for d in with_n_cards 
                                if 'play_card' in d['action_type']])
                print(f"    With {cards_remaining} cards left: "
                      f"{100*card_plays/len(with_n_cards):.1f}% play rate")
    
    def visualize_strategy(self, output_file='strategy_analysis.png'):
        """Create visualizations of strategy."""
        fig, axes = plt.subplots(2, 2, figsize=(14, 10))
        fig.suptitle('Agent Strategy Analysis', fontsize=16, fontweight='bold')
        
        # 1. Standing threshold distribution
        ax = axes[0, 0]
        stand_scores = [d['my_score'] for d in self.decisions 
                       if d['action_type'] == 'stand']
        if stand_scores:
            ax.hist(stand_scores, bins=20, edgecolor='black', alpha=0.7)
            ax.axvline(np.mean(stand_scores), color='red', linestyle='--', 
                      label=f'Mean: {np.mean(stand_scores):.1f}')
            ax.set_xlabel('Score at Standing')
            ax.set_ylabel('Frequency')
            ax.set_title('Standing Score Distribution')
            ax.legend()
            ax.grid(alpha=0.3)
        
        # 2. Card usage by score
        ax = axes[0, 1]
        score_ranges = range(0, 25, 5)
        card_rates = []
        for start in score_ranges:
            decisions_in_range = [d for d in self.decisions 
                                 if start <= d['my_score'] < start + 5]
            if decisions_in_range:
                card_plays = len([d for d in decisions_in_range 
                                if 'play_card' in d['action_type']])
                card_rates.append(100 * card_plays / len(decisions_in_range))
            else:
                card_rates.append(0)
        
        ax.bar([f"{s}-{s+4}" for s in score_ranges], card_rates, 
               edgecolor='black', alpha=0.7)
        ax.set_xlabel('Score Range')
        ax.set_ylabel('Card Usage Rate (%)')
        ax.set_title('Card Play Rate by Score')
        ax.grid(axis='y', alpha=0.3)
        
        # 3. Action distribution
        ax = axes[1, 0]
        action_counts = defaultdict(int)
        for d in self.decisions:
            action_counts[d['action_type']] += 1
        
        # Simplify action types for visualization
        simplified = {
            'end_turn': action_counts['end_turn'],
            'stand': action_counts['stand'],
            'play_+': sum(v for k, v in action_counts.items() if 'play_card_+' in k),
            'play_-': sum(v for k, v in action_counts.items() if 'play_card_-' in k),
        }
        
        colors = ['#3498db', '#2ecc71', '#e74c3c', '#f39c12']
        ax.pie(simplified.values(), labels=simplified.keys(), autopct='%1.1f%%',
               colors=colors, startangle=90)
        ax.set_title('Action Distribution')
        
        # 4. Risk behavior at high scores
        ax = axes[1, 1]
        risk_scores = range(15, 25)
        actions_by_score = {score: {'end_turn': 0, 'stand': 0, 'card': 0} 
                           for score in risk_scores}
        
        for d in self.decisions:
            if d['my_score'] in risk_scores:
                if d['action_type'] == 'end_turn':
                    actions_by_score[d['my_score']]['end_turn'] += 1
                elif d['action_type'] == 'stand':
                    actions_by_score[d['my_score']]['stand'] += 1
                elif 'play_card' in d['action_type']:
                    actions_by_score[d['my_score']]['card'] += 1
        
        # Calculate percentages
        x = list(risk_scores)
        end_turn_pct = []
        stand_pct = []
        card_pct = []
        
        for score in risk_scores:
            total = sum(actions_by_score[score].values())
            if total > 0:
                end_turn_pct.append(100 * actions_by_score[score]['end_turn'] / total)
                stand_pct.append(100 * actions_by_score[score]['stand'] / total)
                card_pct.append(100 * actions_by_score[score]['card'] / total)
            else:
                end_turn_pct.append(0)
                stand_pct.append(0)
                card_pct.append(0)
        
        ax.plot(x, end_turn_pct, marker='o', label='End Turn (Risky)', linewidth=2)
        ax.plot(x, stand_pct, marker='s', label='Stand (Safe)', linewidth=2)
        ax.plot(x, card_pct, marker='^', label='Play Card', linewidth=2)
        ax.set_xlabel('Current Score')
        ax.set_ylabel('Action Frequency (%)')
        ax.set_title('Risk Behavior at High Scores')
        ax.legend()
        ax.grid(alpha=0.3)
        ax.set_xticks(x)
        
        plt.tight_layout()
        plt.savefig(output_file, dpi=150, bbox_inches='tight')
        print(f"\nVisualization saved to: {output_file}")
        plt.close()


def main():
    import argparse
    
    parser = argparse.ArgumentParser(description='Analyze Pazaak agent strategy')
    parser.add_argument('--model', required=True, help='Path to trained model')
    parser.add_argument('--games', type=int, default=100, 
                       help='Number of games to analyze')
    parser.add_argument('--opponent', default='random',
                       choices=['random', 'trained'],
                       help='Type of opponent')
    parser.add_argument('--opponent-model', default=None,
                       help='Path to opponent model (if opponent=trained)')
    parser.add_argument('--output', default='strategy_analysis.png',
                       help='Output visualization filename')
    
    args = parser.parse_args()
    
    print("="*60)
    print("PAZAAK STRATEGY ANALYZER")
    print("="*60)
    print(f"Model: {args.model}")
    print(f"Games: {args.games}")
    print(f"Opponent: {args.opponent}")
    
    analyzer = StrategyAnalyzer(args.model)
    analyzer.analyze_games(
        n_games=args.games,
        opponent_type=args.opponent,
        opponent_path=args.opponent_model
    )
    
    analyzer.generate_report()
    analyzer.visualize_strategy(args.output)
    
    print("\n" + "="*60)
    print("Analysis complete!")
    print("="*60)


if __name__ == "__main__":
    main()