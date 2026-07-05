import random as rand
from board import Board
from agent import Agent


class RandomAgent:
    """
    A simple opponent that always plays a random legal move, and never
    learns (no Q-table, no update()). Mixing games against this into
    training forces our real agents to encounter a much wider variety of
    board states than self-play alone would produce -- including "messy"
    or rare states that two similarly-skilled learning agents tend to
    steer away from. This directly targets the state-coverage gap that
    caused blocks to be missed on states the agent had never seen.
    """
    def __init__(self, mark):
        self.mark = mark
        self.epsilon = 1  # kept for compatibility with code that reads .epsilon

    def choose_move(self, board):
        return rand.choice(board.get_moves())

    def update(self, *args, **kwargs):
        pass  # random agent doesn't learn -- nothing to do here


def play_one_training_game(agent_x, agent_o):
    """
    Plays ONE full game between two agents (agent_x controls 'X',
    agent_o controls 'O'), letting both of them LEARN from the outcome
    by calling update() after every move.

    This function is what gets called thousands of times during training.
    """
    board = Board()

    # We alternate turns. 'X' always goes first, as is standard in tic-tac-toe.
    current_mark = 'X'

    # Each mark can have ONE "pending" transition waiting to be learned from:
    # the (state, move) it just played, whose outcome we don't know yet.
    # We only resolve it once we reach a state where it's that SAME mark's
    # turn to act again (or the game ends) -- see the big comment below for
    # why this matters.
    pending = {'X': None, 'O': None}

    while True:
        agent = agent_x if current_mark == 'X' else agent_o

        # Snapshot the board BEFORE this move -- this is the "state" the
        # agent is reacting to when it picks a move.
        state_before = board.get_state()

        # IMPORTANT FIX: if this mark has a pending transition from its
        # PREVIOUS turn, resolve it right now, using state_before as the
        # "next_state".
        #
        # Why here, and not right after the opponent moved? Because update()
        # computes max_future_q by scanning next_state's empty cells as if
        # THIS SAME AGENT will choose among them next. That's only true if
        # next_state is a board where it's actually this agent's turn again.
        # The state right after the opponent's move is the OPPONENT's turn,
        # not this agent's -- using it would silently teach the agent to
        # evaluate the board from the wrong player's perspective, which
        # corrupts its judgment of what a "good position" even looks like
        # (this was the bug causing it to miss obvious blocks).
        if pending[current_mark] is not None:
            prev_state, prev_move = pending[current_mark]
            # Mid-game reward is 0 -- nobody has won or lost yet. The actual
            # learning signal here comes from max_future_q inside update(),
            # not from this reward value.
            agent.update(prev_state, prev_move, 0, state_before, False)
            pending[current_mark] = None

        move = agent.choose_move(board)
        board.move(move, current_mark)

        # Remember this move as "pending" -- we don't know its true value
        # yet, so we can't update() for it until we circle back to this
        # mark's next turn (handled at the top of the loop above) or the
        # game ends (handled just below).
        pending[current_mark] = (state_before, move)

        winner = board.check_winner()
        no_moves_left = len(board.get_moves()) == 0
        game_over = (winner is not None) or no_moves_left

        if game_over:
            # The game just ended. Figure out the reward for EACH agent
            # and resolve BOTH of their pending transitions using the true
            # final board state -- this part doesn't have the perspective
            # problem, since "game over" is the same fact for both players.
            final_state = board.get_state()

            if winner == 'X':
                reward_x, reward_o = 1, -1
            elif winner == 'O':
                reward_x, reward_o = -1, 1
            else:
                # No winner, and no moves left -- it's a draw.
                reward_x, reward_o = 0, 0

            if pending['X'] is not None:
                sx, mx = pending['X']
                agent_x.update(sx, mx, reward_x, final_state, True)

            if pending['O'] is not None:
                so, mo = pending['O']
                agent_o.update(so, mo, reward_o, final_state, True)

            return winner  # 'X', 'O', or None (draw)

        # Switch turns.
        current_mark = 'O' if current_mark == 'X' else 'X'


def train(num_games=150000):
    """
    Trains two agents via a MIX of self-play and games against a random
    opponent. Returns the trained agents.

    Why the mix? Pure self-play tends to under-explore certain board states
    -- once both agents get decent, they naturally steer away from messy or
    "obviously bad" positions, so the agent never learns what to do if it
    ever DOES end up there (e.g. an opponent leaves an obvious threat
    unblocked, then playing randomly). A random opponent has no such
    tendency -- it wanders into all sorts of positions a skilled opponent
    wouldn't, forcing broader coverage of the state space.
    """
    agent_x = Agent(mark='X', epsilon=0.3)
    agent_o = Agent(mark='O', epsilon=0.3)

    results = {'X': 0, 'O': 0, 'draw': 0}

    for i in range(num_games):
        # EPSILON DECAY: start out exploring a lot (epsilon=0.3 -> lots of
        # random moves, so the agent sees a wide variety of situations early
        # on), then gradually shift toward mostly exploiting what's been
        # learned (epsilon settles down near 0.05). Without decay, the agent
        # would keep playing randomly 30% of the time even after it already
        # knows better moves, which wastes training games and can leave gaps
        # in what it learns to punish (like missing obvious blocks).
        progress = i / num_games
        epsilon = max(0.3 * (1 - progress), 0.05)
        agent_x.epsilon = epsilon
        agent_o.epsilon = epsilon

        # Every 3rd game, play against a random opponent instead of self-play,
        # alternating which side is "random" so both agents get this exposure
        # from both the X and O perspective.
        if i % 3 == 0:
            opponent = RandomAgent(mark='O')
            winner = play_one_training_game(agent_x, opponent)
        elif i % 3 == 1:
            opponent = RandomAgent(mark='X')
            winner = play_one_training_game(opponent, agent_o)
        else:
            winner = play_one_training_game(agent_x, agent_o)

        if winner == 'X':
            results['X'] += 1
        elif winner == 'O':
            results['O'] += 1
        else:
            results['draw'] += 1

        # Print progress occasionally so training doesn't feel like a black box.
        if (i + 1) % 15000 == 0:
            print(f"Games played: {i + 1} | X wins: {results['X']} | "
                  f"O wins: {results['O']} | Draws: {results['draw']} | epsilon: {epsilon:.3f}")

    print("\nTraining complete.")
    print(results)

    return agent_x, agent_o


def play_against_human(agent, agent_mark='O'):
    """
    Lets a human play against a trained agent from the terminal.
    agent_mark is whichever side the AGENT plays as; the human plays the other.
    """
    board = Board()
    human_mark = 'X' if agent_mark == 'O' else 'O'
    current_mark = 'X'

    # Turn off exploration during real play -- we want the agent to always
    # use its best known move now, not occasionally play randomly.
    original_epsilon = agent.epsilon
    agent.epsilon = 0

    while True:
        board.print_board()
        winner = board.check_winner()
        if winner is not None:
            print(f"{winner} wins!")
            break
        if len(board.get_moves()) == 0:
            print("It's a draw!")
            break

        if current_mark == human_mark:
            move = int(input(f"Your move ({human_mark}), pick a cell 1-9: "))
        else:
            move = agent.choose_move(board)
            print(f"Agent ({agent_mark}) plays: {move}")

        success = board.move(move, current_mark)
        if not success:
            print("That cell is taken, try again.")
            continue

        current_mark = 'O' if current_mark == 'X' else 'X'

    agent.epsilon = original_epsilon  # restore in case agent is reused for more training


if __name__ == "__main__":
    trained_x, trained_o = train(num_games=150000)

    # Loop so you can play multiple games without retraining every time.
    # Training only needs to happen ONCE per run of this script -- the
    # trained_o agent's Q-table stays in memory and can be reused for as
    # many games as you want.
    while True:
        play_against_human(trained_o, agent_mark='O')

        again = input("\nPlay again? (y/n): ").strip().lower()
        if again != 'y':
            print("Thanks for playing!")
            break