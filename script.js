// ---- Board state ----
// Index 0-8 maps to cell numbers 1-9, matching board.py's get_state()
// (index i -> cell i+1), so the exact same keys line up with Q_DATA.
let board = Array(9).fill(' ');
let humanMark = 'X';
let agentMark = 'O';
let gameOver = false;

const WIN_COMBOS = [
  [0, 1, 2], [3, 4, 5], [6, 7, 8], // rows
  [0, 3, 6], [1, 4, 7], [2, 5, 8], // columns
  [0, 4, 8], [2, 4, 6],            // diagonals
];

const cells = document.querySelectorAll('.cell');
const statusEl = document.getElementById('status');
const logEl = document.getElementById('log');
const resetBtn = document.getElementById('reset-btn');
const markToggle = document.getElementById('mark-toggle');
const tableSizeEl = document.getElementById('table-size');

tableSizeEl.textContent = Object.keys(Q_DATA.o).length + Object.keys(Q_DATA.x).length;

// ---- Mirrors board.py's check_winner() ----
function checkWinner(b) {
  for (const [a, c, d] of WIN_COMBOS) {
    if (b[a] !== ' ' && b[a] === b[c] && b[c] === b[d]) {
      return b[a];
    }
  }
  return null;
}

function getMoves(b) {
  const moves = [];
  for (let i = 0; i < 9; i++) {
    if (b[i] === ' ') moves.push(i + 1);
  }
  return moves;
}

// ---- Mirrors agent.py's choose_move(), with epsilon=0 (pure exploitation) ----
// since this is real play, not training -- we always want the agent's best
// known move, same as play_against_human() does in Python.
function agentChooseMove(b, mark) {
  const table = mark === 'X' ? Q_DATA.x : Q_DATA.o;
  const state = b.join('');
  const moves = getMoves(b);

  let bestValue = -Infinity;
  let bestMoves = [];

  for (const move of moves) {
    const key = state + '_' + move;
    const value = key in table ? table[key] : 0;

    if (value > bestValue) {
      bestValue = value;
      bestMoves = [move];
    } else if (value === bestValue) {
      bestMoves.push(move);
    }
  }

  return bestMoves[Math.floor(Math.random() * bestMoves.length)];
}

function render() {
  cells.forEach((cell, i) => {
    const mark = board[i];
    cell.textContent = mark === ' ' ? '' : mark;
    cell.classList.toggle('mark-o', mark === 'O');
    cell.disabled = mark !== ' ' || gameOver || humanMark !== currentTurn();
  });
}

function currentTurn() {
  // Whoever has placed fewer marks moves next -- X always starts.
  const xCount = board.filter(m => m === 'X').length;
  const oCount = board.filter(m => m === 'O').length;
  return xCount === oCount ? 'X' : 'O';
}

function logMove(mark, cell) {
  const p = document.createElement('p');
  p.className = 'line ' + (mark === 'X' ? 'log-entry-x' : 'log-entry-o');
  p.textContent = `> ${mark} -> cell ${cell}`;
  logEl.appendChild(p);
  logEl.scrollTop = logEl.scrollHeight;
}

function setStatus(text, kind) {
  statusEl.textContent = text;
  statusEl.className = 'status-value' + (kind ? ' ' + kind : '');
}

function endCheck() {
  const winner = checkWinner(board);
  if (winner) {
    gameOver = true;
    if (winner === humanMark) {
      setStatus(`${winner} wins -- you beat the agent!`, 'win');
    } else {
      setStatus(`${winner} wins -- agent takes it`, 'lose');
    }
    return true;
  }
  if (getMoves(board).length === 0) {
    gameOver = true;
    setStatus("it's a draw", 'draw');
    return true;
  }
  return false;
}

function agentTurnIfNeeded() {
  if (gameOver) return;
  if (currentTurn() !== agentMark) return;

  // Small delay so the agent's move doesn't feel instantaneous/robotic.
  setTimeout(() => {
    const move = agentChooseMove(board, agentMark);
    board[move - 1] = agentMark;
    logMove(agentMark, move);
    render();

    if (!endCheck()) {
      setStatus(`your move (${humanMark})`);
    }
  }, 350);
}

function handleCellClick(e) {
  if (gameOver) return;
  const cell = parseInt(e.currentTarget.dataset.cell, 10);
  if (board[cell - 1] !== ' ') return;
  if (currentTurn() !== humanMark) return;

  board[cell - 1] = humanMark;
  logMove(humanMark, cell);
  render();

  if (!endCheck()) {
    setStatus('agent thinking...');
    agentTurnIfNeeded();
  }
}

function resetGame() {
  board = Array(9).fill(' ');
  gameOver = false;
  logEl.innerHTML = '';
  render();

  if (currentTurn() === humanMark) {
    setStatus(`your move (${humanMark})`);
  } else {
    setStatus('agent thinking...');
    agentTurnIfNeeded();
  }
}

cells.forEach(cell => cell.addEventListener('click', handleCellClick));
resetBtn.addEventListener('click', resetGame);

markToggle.addEventListener('click', (e) => {
  const btn = e.target.closest('.toggle-btn');
  if (!btn) return;

  humanMark = btn.dataset.mark;
  agentMark = humanMark === 'X' ? 'O' : 'X';

  markToggle.querySelectorAll('.toggle-btn').forEach(b => {
    b.classList.toggle('active', b === btn);
  });

  resetGame();
});

render();
setStatus(`your move (${humanMark})`);