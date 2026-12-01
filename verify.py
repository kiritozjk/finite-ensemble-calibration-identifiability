import itertools as it
import math
from fractions import Fraction as F
import numpy as np
import sympy as sp
from scipy.linalg import expm
from scipy.optimize import linear_sum_assignment, milp, Bounds, LinearConstraint
from scipy.sparse import lil_matrix

# B06: exact lower bound polynomial integral and orthogonality under trigonometric substitution.
# sin^3(theta) sin(N theta) is a cosine polynomial with lowest frequency N-3.
u=sp.symbols('u');N=15;M=11;b=sp.Rational(1,10);a=sp.Rational(1,2*(N+2))
U=sp.chebyshevu(N-1,u)
# dx=du/2, f^2=a^2 (1-u^2)^3 U^2
poly=sp.Poly(sp.expand((1-u*u)**3*U**2),u)
integ=sum(coef*sp.Rational(2,power[0]+1) for power,coef in poly.terms() if power[0]%2==0)
R=sp.factor(b*b*a*a*integ/2)
formula=b*b*a*a/4*(sp.Rational(16,15)+sp.Rational(240,(4*N*N-1)*(4*N*N-9)*(4*N*N-25)))
assert R==formula==sp.Rational(778759,337591918125)
# moment integrals reduce to integrals of polynomial in u times (1-u^2)^(3/2).
for j in range(M+1):
 pol=sp.Poly(sp.expand(U*(1+u)**j),u)
 val=sum(coef*sp.pi*sp.Rational(3*math.factorial(power[0]),4**(power[0]//2+1)*math.factorial(power[0]//2)*math.factorial(power[0]//2+2)) for power,coef in pol.terms() if power[0]%2==0)
 assert sp.simplify(val)==0
print('B06 rational R',R,'lower RMS pp',100*math.sqrt(float(R)),'upper',100*math.sqrt(float(b*b/(6*(M+1)*(M+2)))),'unrestricted',100*math.sqrt(float(b/2-b*b/3)))

# B06 stronger derivative-bound construction: Cauchy-Schwarz yields |f'|<=2aN.
a_new=sp.Rational(1,2*N)
Rnew=sp.factor(R*(a_new/a)**2)
assert Rnew>=b*b/(15*N*N)
print('B06 strengthened rational R',Rnew,'RMS pp',100*math.sqrt(float(Rnew)))

