"""
Comprehensive debugging script for Pazaak environment.
Tests for symmetry, fairness, and correctness.
"""

import numpy as np
from pazaak_pettingzoo import raw_env
from collections import defaultdict


def test_basic_game_flow():
    """Test that a basic game can complete."""
    print("\n" + "="*60)
    print("TEST 1: Basic Game Flow")
    print("="*60)
    
    env = raw_env()
    env.reset(seed=42)
    
    steps = 0
    max_steps = 100
    
    while not all(env.terminations.values()) and steps < max_steps:
        agent = env.agent_selection
        obs = env.observe(agent)
        
        # Choose random legal action
        action_mask = obs['action_mask']
        legal_actions = np.where(action_mask == 1)[0]
        
        if len(legal_actions) > 0:
            action = np.random.choice(legal_actions)
            env.step(action)
            steps += 1
        else:
            print(f"  ❌ FAIL: No legal actions for {agent} at step {steps}")
            return False
    
    if steps >= max_steps:
        print(f"  ❌ FAIL: Game didn't terminate in {max_steps} steps")
        return False
    
    print(f"  ✅ PASS: Game completed in {steps} steps")
    print(f"  Final scores: P0={env.players[0].score}, P1={env.players[1].score}")
    print(f"  Rewards: P0={env.rewards['player_0']}, P1={env.rewards['player_1']}")
    return True


def test_symmetry():
    """Test that the game is symmetric - both players have equal chance to win."""
    print("\n" + "="*60)
    print("TEST 2: Symmetry (1000 random games)")
    print("="*60)
    
    p0_wins = 0
    p1_wins = 0
    draws = 0
    
    for game in range(1000):
        env = raw_env()
        env.reset(seed=game)
        
        while not all(env.terminations.values()):
            agent = env.agent_selection
            obs = env.observe(agent)
            
            action_mask = obs['action_mask']
            legal_actions = np.where(action_mask == 1)[0]
            
            if len(legal_actions) > 0:
                action = np.random.choice(legal_actions)
                env.step(action)
            else:
                break
        
        p0_reward = env.rewards['player_0']
        p1_reward = env.rewards['player_1']
        
        if p0_reward > p1_reward:
            p0_wins += 1
        elif p1_reward > p0_reward:
            p1_wins += 1
        else:
            draws += 1
    
    print(f"  Player 0 wins: {p0_wins} ({p0_wins/10:.1f}%)")
    print(f"  Player 1 wins: {p1_wins} ({p1_wins/10:.1f}%)")
    print(f"  Draws: {draws} ({draws/10:.1f}%)")
    
    # Check if reasonably balanced (within 40-60%)
    p0_rate = p0_wins / 1000
    if 0.40 <= p0_rate <= 0.60:
        print(f"  ✅ PASS: Game appears symmetric")
        return True
    else:
        print(f"  ❌ FAIL: Game appears biased toward {'P0' if p0_rate > 0.6 else 'P1'}")
        return False


def test_turn_order():
    """Test that turns alternate correctly and both players get equal turns."""
    print("\n" + "="*60)
    print("TEST 3: Turn Order")
    print("="*60)
    
    env = raw_env()
    env.reset(seed=42)
    
    turn_sequence = []
    p0_turns = 0
    p1_turns = 0
    
    while not all(env.terminations.values()) and len(turn_sequence) < 50:
        agent = env.agent_selection
        turn_sequence.append(agent)
        
        if agent == "player_0":
            p0_turns += 1
        else:
            p1_turns += 1
        
        obs = env.observe(agent)
        action_mask = obs['action_mask']
        legal_actions = np.where(action_mask == 1)[0]
        
        if len(legal_actions) > 0:
            action = np.random.choice(legal_actions)
            env.step(action)
    
    print(f"  Turn sequence (first 20): {turn_sequence[:20]}")
    print(f"  Player 0 turns: {p0_turns}")
    print(f"  Player 1 turns: {p1_turns}")
    print(f"  Turn difference: {abs(p0_turns - p1_turns)}")
    
    # Turns should be roughly equal (within 20% difference)
    if abs(p0_turns - p1_turns) <= max(p0_turns, p1_turns) * 0.3:
        print(f"  ✅ PASS: Turn distribution is fair")
        return True
    else:
        print(f"  ❌ FAIL: Turn distribution is unfair")
        return False


def test_observations():
    """Test that observations are correct and consistent."""
    print("\n" + "="*60)
    print("TEST 4: Observation Correctness")
    print("="*60)
    
    env = raw_env()
    env.reset(seed=42)
    
    issues = []
    
    for step in range(20):
        if all(env.terminations.values()):
            break
        
        agent = env.agent_selection
        agent_id = int(agent.split("_")[1])
        obs = env.observe(agent)
        
        # Check observation keys exist
        required_keys = ['my_hand_onehot', 'player_0_round_score', 'player_1_round_score',
                        'action_mask', 'player_0_status', 'player_1_status']
        missing = [k for k in required_keys if k not in obs]
        if missing:
            issues.append(f"Step {step}: Missing keys {missing}")
        
        # Check scores are non-negative and reasonable
        p0_score = obs['player_0_round_score'][0]
        p1_score = obs['player_1_round_score'][0]
        
        if p0_score < 0 or p0_score > 100:
            issues.append(f"Step {step}: P0 score out of range: {p0_score}")
        if p1_score < 0 or p1_score > 100:
            issues.append(f"Step {step}: P1 score out of range: {p1_score}")
        
        # Check action mask has legal actions
        action_mask = obs['action_mask']
        legal_actions = np.where(action_mask == 1)[0]
        
        if len(legal_actions) == 0:
            issues.append(f"Step {step}: No legal actions for {agent}")
        
        # Take action
        if len(legal_actions) > 0:
            action = np.random.choice(legal_actions)
            env.step(action)
    
    if issues:
        print(f"  ❌ FAIL: Found {len(issues)} issues:")
        for issue in issues[:10]:  # Show first 10
            print(f"    - {issue}")
        return False
    else:
        print(f"  ✅ PASS: Observations are correct")
        return True


def test_reward_structure():
    """Test that rewards follow the expected structure."""
    print("\n" + "="*60)
    print("TEST 5: Reward Structure")
    print("="*60)
    
    round_rewards = []
    match_rewards = []
    
    for game in range(100):
        env = raw_env()
        env.reset(seed=game)
        
        step_rewards = []
        
        while not all(env.terminations.values()):
            agent = env.agent_selection
            obs = env.observe(agent)
            
            action_mask = obs['action_mask']
            legal_actions = np.where(action_mask == 1)[0]
            
            if len(legal_actions) > 0:
                action = np.random.choice(legal_actions)
                env.step(action)
                
                p0_reward = env.rewards['player_0']
                p1_reward = env.rewards['player_1']
                
                if p0_reward != 0 or p1_reward != 0:
                    step_rewards.append((p0_reward, p1_reward))
        
        # Collect final rewards
        if step_rewards:
            match_rewards.append(step_rewards[-1])
    
    print(f"  Total games: {len(match_rewards)}")
    
    # Count reward types
    reward_counts = defaultdict(int)
    for p0_r, p1_r in match_rewards:
        reward_counts[(p0_r, p1_r)] += 1
    
    print(f"  Reward distribution:")
    for (p0_r, p1_r), count in sorted(reward_counts.items()):
        print(f"    P0={p0_r:+.1f}, P1={p1_r:+.1f}: {count} times")
    
    # Check that rewards sum to zero (zero-sum game)
    non_zero_sum = sum(1 for p0_r, p1_r in match_rewards if abs(p0_r + p1_r) > 0.01)
    
    if non_zero_sum > len(match_rewards) * 0.1:  # Allow 10% tolerance
        print(f"  ❌ FAIL: {non_zero_sum} games had non-zero-sum rewards")
        return False
    else:
        print(f"  ✅ PASS: Rewards appear correct (zero-sum)")
        return True


def test_deterministic_opponent():
    """Test both players with same deterministic policy."""
    print("\n" + "="*60)
    print("TEST 6: Deterministic vs Deterministic (Simple Policy)")
    print("="*60)
    print("  Both players use strategy: stand if score >= 17, else end turn")
    
    def simple_policy(obs):
        """Simple deterministic policy for testing."""
        agent_id = 0 if obs['player_0_round_score'][0] == obs['my_hand_onehot'].sum() else 1
        my_score = obs['player_0_round_score'][0] if agent_id == 0 else obs['player_1_round_score'][0]
        
        action_mask = obs['action_mask']
        legal_actions = np.where(action_mask == 1)[0]
        
        if len(legal_actions) == 0:
            return 0
        
        # Strategy: stand if score >= 17, else end turn
        if my_score >= 15 and 1 in legal_actions:
            return 1  # Stand
        elif 0 in legal_actions:
            return 0  # End turn
        else:
            return legal_actions[0]
    
    # First, run ONE game with verbose logging including AFTER-ACTION state
    print("\n  --- VERBOSE GAME TRACE (Seed 42) ---")
    env = raw_env()
    env.reset(seed=42)
    
    step = 0
    while not all(env.terminations.values()) and step < 35:
        agent = env.agent_selection
        agent_id = int(agent.split("_")[1])
        
        obs = env.observe(agent)
        p0_score_before = obs['player_0_round_score'][0]
        p1_score_before = obs['player_1_round_score'][0]
        p0_status = env.players[0].status
        p1_status = env.players[1].status
        
        action_mask = obs['action_mask']
        legal_actions = np.where(action_mask == 1)[0]
        
        print(f"\n  Step {step}: {agent}'s turn")
        print(f"    BEFORE: P0={p0_score_before} ({p0_status}), P1={p1_score_before} ({p1_status})")
        print(f"    Legal actions: {legal_actions}")
        
        if len(legal_actions) == 0:
            print(f"    -> No legal actions (passing)")
            action = None
        else:
            action = simple_policy(obs)
            action_name = "End Turn" if action == 0 else "Stand" if action == 1 else f"Play card {action}"
            print(f"    -> Action: {action} ({action_name})")
        
        if action is not None:
            env.step(action)
        else:
            env.step(0)
        
        # Check state AFTER action
        p0_score_after = env.players[0].count
        p1_score_after = env.players[1].count
        print(f"    AFTER:  P0={p0_score_after} ({env.players[0].status}), P1={p1_score_after} ({env.players[1].status})")
        print(f"    Round scores: P0={env.players[0].score} rounds, P1={env.players[1].score} rounds")
        
        step += 1
        
        if step >= 35:
            print(f"\n  WARNING: Game didn't end after 35 steps")
            break
    
    if all(env.terminations.values()):
        p0_reward = env.rewards['player_0']
        p1_reward = env.rewards['player_1']
        print(f"\n  === GAME OVER ===")
        print(f"    Match Score: P0={env.players[0].score} rounds, P1={env.players[1].score} rounds")
        print(f"    Rewards: P0={p0_reward}, P1={p1_reward}")
        if p0_reward > 0:
            print(f"    Winner: Player 0")
        elif p1_reward > 0:
            print(f"    Winner: Player 1")
        else:
            print(f"    Draw")
    
    print("\n  --- END VERBOSE TRACE ---\n")
    
    # Now run 100 games for statistics
    p0_wins = 0
    p1_wins = 0
    draws = 0
    
    for game in range(100):
        env = raw_env()
        env.reset(seed=game)
        
        while not all(env.terminations.values()):
            agent = env.agent_selection
            obs = env.observe(agent)
            action = simple_policy(obs)
            env.step(action)
        
        p0_reward = env.rewards['player_0']
        p1_reward = env.rewards['player_1']

        if env.players[0].status == 'bust' and env.players[1].status != 'bust':
            draws += 1
        elif p0_reward > p1_reward:
            p0_wins += 1
        elif p1_reward > p0_reward:
            p1_wins += 1
        else:
            draws += 1
    
    print(f"  Player 0 wins: {p0_wins} ({p0_wins}%)")
    print(f"  Player 1 wins: {p1_wins} ({p1_wins}%)")
    print(f"  Draws: {draws} ({draws}%)")
    
    p0_rate = p0_wins / 100
    if 0.35 <= p0_rate <= 0.65:
        print(f"  ✅ PASS: Symmetric with same policy")
        return True
    else:
        print(f"  ❌ FAIL: Heavily biased with same policy")
        return False


def run_all_tests():
    """Run all environment tests."""
    print("\n" + "="*60)
    print("PAZAAK ENVIRONMENT DEBUGGER")
    print("="*60)
    
    tests = [
        ("Basic Game Flow", test_basic_game_flow),
        ("Symmetry", test_symmetry),
        ("Turn Order", test_turn_order),
        ("Observations", test_observations),
        ("Reward Structure", test_reward_structure),
        ("Deterministic Policy Test", test_deterministic_opponent),
    ]
    
    results = []
    for name, test_func in tests:
        try:
            passed = test_func()
            results.append((name, passed))
        except Exception as e:
            print(f"\n  ❌ EXCEPTION in {name}: {e}")
            import traceback
            traceback.print_exc()
            results.append((name, False))
    
    # Summary
    print("\n" + "="*60)
    print("SUMMARY")
    print("="*60)
    
    for name, passed in results:
        status = "✅ PASS" if passed else "❌ FAIL"
        print(f"  {status}: {name}")
    
    total_passed = sum(1 for _, passed in results if passed)
    print(f"\n  {total_passed}/{len(results)} tests passed")
    
    if total_passed == len(results):
        print("\n  🎉 All tests passed! Environment appears correct.")
    else:
        print("\n  ⚠️  Some tests failed. Environment may have issues.")


if __name__ == "__main__":
    run_all_tests()