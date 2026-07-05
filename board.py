import numpy as np
class Board:
    
    def __init__(self):
        self.grid = {1:' ', 2:' ',3:' ',4:' ',5:' ',6:' ',7:' ',8:' ',9:' '}
    def get_moves(self):
        moves = []
        for i in range(1,10):
            if self.grid[i] == ' ':
                moves.append(i)
        return moves
    def move(self,cell: int, mark):
      
        if self.grid[cell] == ' ':
            self.grid[cell] = mark
            return True
        return False
        

    def check_winner(self):
        winCombination = np.array([
            [1,2,3],
            [1,4,7],
            [1,5,9],
            [2,5,8],
            [3,6,9],
            [3,5,7],
            [6,5,4],
            [9,8,7],
            ])
        for row in winCombination:
            x = 0
            o = 0
            for column in row:
                if x == 1 and o == 1:
                    break
                else:
                    if self.grid[column] == 'X':
                        x+=1
                        
                    elif self.grid[column] == 'O':
                        o+=1
            if x == 3:
                return 'X'
            elif o == 3:
                return 'O'
        return None

    def print_board(self):
        i = 1
        cellNumber = 1
        while i < 4:
            j = 1
            while j < 4:
                print(f"[{self.grid[cellNumber]}]",end="")
                cellNumber +=1
                j+=1 
            print('\n')        
            i+=1
    def reset(self):
        for i in range(1,10):
            self.grid[i] = ' '

    def get_state(self):
        return tuple(self.grid[i] for i in range(1,10))
