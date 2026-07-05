import random as r


class Agent:
    def __init__(self, mark, epsilon=0.1):
        # Which mark this agent plays as: 'X' or 'O'.
        # We store it so later (in train.py) we know which side this agent is on.
        self.mark = mark

        # Exploration rate. This is the probability that the agent picks a
        # RANDOM move instead of its "best known" move. Without this, the
        # agent could get stuck always repeating the same moves and never
        # discover better ones. 0.1 means "explore 10% of the time."
        self.epsilon = epsilon

        # The Q-table: the agent's memory of experience.
        # Key   = (state, move)  -> a tuple bundling "the board situation"
        #                            and "the move being considered"
        # Value = a number representing how good that move has historically
        #          turned out to be, based on games played so far.
        # It starts empty because the agent hasn't played any games yet.
        self.q_table = {}

        # Learning rate. Controls how much we trust NEW information vs. what
        # we already believed. 0.1 means: every time we learn something new,
        # we only shift our old belief 10% of the way toward it, rather than
        # fully overwriting it. This smooths out randomness/noise across the
        # thousands of games we'll train on.
        self.alpha = 0.1

        # Discount factor. Controls how much the agent cares about FUTURE
        # rewards vs. immediate ones. 0.9 means future outcomes still matter
        # a lot, but slightly less than what happens right now. This is what
        # lets the agent "look ahead" instead of only judging the very next
        # move in isolation.
        self.gamma = 0.9

    def choose_move(self, board):
        # Snapshot of the current board, e.g. (' ', 'X', ' ', 'O', ' ', ' ', ' ', ' ', ' ')
        # This is how the agent "recognizes" the situation it's in.
        state = board.get_state()

        # List of empty cell numbers the agent could legally play, e.g. [2, 3, 5, 6, 7, 8, 9]
        moves = board.get_moves()

        # EXPLORATION: random.random() returns a random float between 0.0 and 1.0.
        # If epsilon = 0.1, there's a 10% chance this condition is True.
        # This is the agent occasionally trying something random, on purpose,
        # so it doesn't get stuck only ever repeating what it already knows.
        if r.random() < self.epsilon:
            return r.choice(moves)

        # EXPLOITATION: otherwise, look up how good each possible move is,
        # according to what the agent has learned so far, and pick the best one.

        best_value = -float('inf')
        best_moves = []  # collect ALL moves tied for the best value, not just one

        for move in moves:
            # Look up this exact (state, move) pair in the Q-table.
            # .get(key, default) means: "give me the value for this key if it
            # exists; if it doesn't exist yet, give me 0 instead of crashing."
            # A value of 0 here just means "no experience yet, treat as neutral."
            #
            # NOTE: (state, move) is ONE single key -- a tuple containing two
            # things (the board state tuple, and the move number) bundled
            # together. It is not two separate arguments to .get().
            value = self.q_table.get((state, move), 0)

            if value > best_value:
                # Found a new best -- clear out the old ties, start a fresh list.
                best_value = value
                best_moves = [move]
            elif value == best_value:
                # Tied with the current best -- add it as another candidate.
                # WITHOUT this, ties always silently default to whichever move
                # was checked FIRST (typically the lowest cell number), which
                # is not a real decision -- it's an accidental bias. This
                # matters a lot early in a state's life, before the Q-table
                # has real data and everything is still tied at 0.
                best_moves.append(move)

        # Pick randomly among whichever moves tied for best. If there's only
        # one, this just returns that one.
        return r.choice(best_moves)

    def update(self, state, move, reward, next_state, done):
        # This method is called AFTER a move has been made, once we know
        # what happened as a result (reward) and what the board looks like now
        # (next_state). This is where actual learning happens: we adjust our
        # belief about how good (state, move) was.

        # Grab whatever we currently believe about this (state, move) pair.
        # 0 if we've never encountered this exact situation+move before.
        old_value = self.q_table.get((state, move), 0)

        if done:
            # If the game ended on this move (win, loss, or draw), there is no
            # "next move" to look ahead into -- the game is over. So there is
            # no future value to add in.
            max_future_q = 0
        else:
            # If the game is still going, we want to know: from the resulting
            # board (next_state), what's the BEST move the agent could make
            # next, according to what it currently knows? This is what lets
            # the agent's judgment of "was this move good" account for what
            # opportunities it leads to, not just the immediate reward.
            #
            # WHY THIS MATTERS: mid-game, "reward" is usually just 0 -- nobody
            # has won or lost yet. So if update() only used "reward" alone,
            # the agent would learn almost nothing until the very last move
            # of each game. max_future_q is what lets credit for eventually
            # winning "flow backward" onto the earlier moves that set it up.
            # A move that leads to a strong position (high max_future_q) gets
            # judged as good, even before any game-ending reward exists yet.

            # Start assuming the worst, same reasoning as in choose_move.
            max_future_q = -float('inf')

            # next_state is a tuple of 9 characters. Tuples are indexed
            # 0 through 8 in Python, but our board's cells are numbered 1
            # through 9. So we loop through indices 0-8, and whenever we find
            # an empty cell, we convert that index back into a real cell
            # number by adding 1.
            for i in range(9):
                if next_state[i] == ' ':
                    next_move = i + 1  # convert tuple index -> board cell number

                    # How good does this potential next move look, based on
                    # what the agent currently knows? Default to 0 if unseen.
                    value = self.q_table.get((next_state, next_move), 0)

                    if value > max_future_q:
                        max_future_q = value

            # Safety net: if next_state somehow had zero empty cells (shouldn't
            # normally happen mid-game), don't leave max_future_q at -infinity.
            if max_future_q == -float('inf'):
                max_future_q = 0

        # THE ACTUAL LEARNING FORMULA (Q-learning update rule):
        #
        #   new_value = old_value + alpha * (target - old_value)
        #
        # where target = reward + gamma * max_future_q
        #
        # Intuition:
        # - "reward + gamma * max_future_q" is our new, freshly-observed
        #   estimate of how good (state, move) really was: the immediate
        #   reward we got, plus a discounted (gamma) estimate of the best
        #   value achievable from here onward.
        # - "(target - old_value)" is the "error" -- how far off our old
        #   belief was compared to this new evidence.
        # - "alpha * error" means we only shift our belief a FRACTION of the
        #   way toward the new evidence, rather than fully overwriting it.
        #   This keeps learning stable across thousands of noisy games,
        #   instead of wildly swinging after every single game.
        new_value = old_value + self.alpha * (reward + self.gamma * max_future_q - old_value)

        # Save the updated belief back into the table, so future choose_move()
        # calls (and future update() calls) can build on this.
        self.q_table[(state, move)] = new_value