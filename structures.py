# ACTIVATION FUNCTIONS

def ReLU(x: float) -> float:
    return x if x > 0 else 0

def LeakyReLU(x: float) -> float:
    return x if x > 0 else 0.01*x

# MATRIX AND VECTOR DEFINITIONS

class Matrix():

    def __init__(self, rows: int, cols: int):
        self.data = []
        self.rows = rows
        self.cols = cols
        self.size = rows*cols
        for i in range(rows):
            self.data.append([0]*cols)

    def printData(self, fancy = False):
        if fancy:
            print(f"{self.rows} x {self.cols} matrix with {self.size} entries")
        for row in self.data:
            print(row)

    def updateEntry(self, row, col, value):
        self.data[row][col] = value

class Vector(Matrix): # columns only

    def __init__(self, size: int):
        super().__init__(size, 1)

    def updateEntry(self, row, value):
        self.data[row][0] = value

# MATRIX OPERATIONS

def transpose(M: Matrix) -> Matrix:
    result = Matrix(M.cols, M.rows)
    for i in range(M.cols): # ROWS of transpose
        for j in range(M.rows): # COLS of transpose
            result.updateEntry(i, j, M.data[j][i])
    return result

def dotProduct(u: Vector, v: Vector) -> float:
    if u.size != v.size:
        raise Exception("incompatible matrices")
    result = 0
    for i in range(u.size):
        result += u.data[i][0]*v.data[i][0]
    return result

def matmul(A: Matrix, B: Matrix) -> Matrix:
    if A.cols != B.rows:
        raise Exception("incompatible matrices")
    result = Matrix(A.rows, B.cols)
    BT = transpose(B) # We take dot products of rows and columns instead as the dot products of the transposes of relevant rows; transpose B first
    for i in range(A.rows):
        for j in range(B.cols):
            Ai = Matrix(1, A.cols) # Pull out relevant row of A
            Ai.data[0] = A.data[i] # Make sure to put the row vector INSIDE the larger matrix; [0]
            AiT = transpose(Ai) # Transpose row of A for dot product

            BTj = Matrix(1, BT.cols) # Pull out relevant col of BT (transposed as row)
            BTj.data[0] = BT.data[j]
            Bj = transpose(BTj)
            current_val = dotProduct(AiT, Bj)
            result.updateEntry(i,j,current_val)
    return result

def identity(size: int) -> Matrix:
    result = Matrix(size, size)
    for i in range(size):
        result.updateEntry(i,i,1)
    return result

x = Vector(3)
x.updateEntry(0,99)
x.updateEntry(1,67)
x.updateEntry(2,29)

M = identity(3)

M.printData(True)
x.printData(True)

Mx = matmul(M,x)
Mx.printData(True)