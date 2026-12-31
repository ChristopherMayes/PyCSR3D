(* Symbolic check of "Exact potentials for the 3D steady-state CSR wakefield",
   https://christophermayes.github.io/PyCSR3D/derivation

   Differentiates the potentials, Eqs. (17)-(19), and shows that the result is
   exactly the force of a point charge on a circle. It takes a few seconds.

   Units: lengths in rho, fields in e/(4 Pi eps0 rho^2), and B means c B.
   al = retarded half-angle, be = beta, q = 1 + x.                          *)

ClearAll["Global`*"];

q = 1 + x;
co = Cos[2 al];  si = Sin[2 al];
rr = x^2 + y^2;                              (* r^2 *)
kk = rr + 2 q (1 - co);                      (* kappa^2 *)
kap = Sqrt[kk];
xi = al - be kap/2;
Dn = kap - be q si;

(* ---------- 1. The potentials, Eqs. (17)-(19) ---------- *)

m = -4 q/rr;
ellF = EllipticF[al, m];
ellE = EllipticE[al, m];
a = 1 + q^2 + y^2;
dd = rr + 4 q;
up = q^2 - 1 + y^2;
um = q^2 - 1 - y^2;
g = 2 q - be^2 a;

psiS = -(1 - be^2 q co)/(be^2 q Dn);

psiX = (1 + be^2 q)/(be^2 Sqrt[rr]) ellF +
       (um - be^2 q up)/(be^2 Sqrt[rr] dd) ellE +
       g um si/(be^2 rr dd kap) -
       q (q - co) (1 - be^2 co)/(be kap Dn) + x si/Dn;

psiY = y (ellF/Sqrt[rr] + g/(be^2 Sqrt[rr] dd) ellE +
       2 q g si/(be^2 rr dd kap) - q (1 - be^2 co)/(be kap Dn));

(* ---------- 2. Differentiate: (be^2/2) d psi/d xi at fixed x, y ---------- *)

(* k is a symbol for kappa. The second rule is the root that comes from the
   elliptic integrals: Sqrt[1 - m Sin[al]^2] = kappa/r                      *)
root = 1 - m Sin[al]^2;
useKappa = {kk^p_ :> k^(2 p), root^p_ :> k^(2 p) rr^(-p)};
along[psi_] := be^2/2 (D[psi, al] /. useKappa)/(D[xi, al] /. useKappa);

{derS, derX, derY} = along /@ {psiS, psiX, psiY};

Print["Elliptic integrals are gone: ",
  FreeQ[{derS, derX, derY}, EllipticF | EllipticE]];

(* ---------- 3. The forces that we expect ---------- *)

(* The Lienard-Wiechert fields with R = {q - co, y, si}, and
   h = 1 - be^2 q co:   E = (h (R - k v) - k Dk acc)/Dk^3,  B = R x E/k      *)
Dk = k - be q si;
h = 1 - be^2 q co;

expectS = (h (si - be k co) - be^2 k Dk si)/Dk^3;
expectX = q (h (q - co - be k si + be^2 (1 - q co)) +
             be^2 Dk (k co - be q si))/Dk^3;
expectY = q y (h (1 - be^2 co) - be^3 Dk si)/Dk^3;

(* The same from the vectors, to check the three lines above *)
R = {q - co, y, si};
v = be {si, 0, co};
acc = be^2 {-co, 0, si};
n = R/k;
Ef = (1 - be^2) (n - v)/((1 - n . v)^3 k^2) +
     Cross[n, Cross[n - v, acc]]/((1 - n . v)^3 k);
Bf = Cross[n, Ef];
fieldS = Ef[[3]];
fieldX = q (Ef[[1]] - be Bf[[2]]);
fieldY = q (Ef[[2]] + be Bf[[1]]);

(* ---------- 4. Compare ---------- *)

(* Write everything as a rational function of the independent variables
   x, k, be and tt = Tan[al], with y^2 = kappa^2 - x^2 - 4 q Sin[al]^2      *)
s2 = tt^2/(1 + tt^2);
rational[f_] := Expand[f, y] //. {rr -> k^2 - 4 q s2,
    y^p_ :> (k^2 - x^2 - 4 q s2)^(p/2), Sin[al]^p_ :> s2^(p/2),
    co -> 1 - 2 s2, si -> 2 tt/(1 + tt^2)};
simplify[f_] := Together[rational[f]];

Print["Derivative of the potential minus the expected force: ",
  {simplify[derS - expectS], simplify[derX - expectX],
   simplify[derY/y - expectY/y]}];
Print["Expected force minus the textbook fields:             ",
  {simplify[expectS - fieldS], simplify[expectX - fieldX],
   simplify[expectY/y - fieldY/y]}];

Print["Es = ", expectS /. {Cos[2 al] -> c, Sin[2 al] -> s}];
Print["Fx = ", expectX /. {Cos[2 al] -> c, Sin[2 al] -> s}];
Print["Fy = ", expectY /. {Cos[2 al] -> c, Sin[2 al] -> s}];
