"""For every included paper: does the text (references removed) mention validity at all? Same rule for all."""
import csv,fitz,re,sys,math,unicodedata
from concurrent.futures import ProcessPoolExecutor
sys.stdout.reconfigure(encoding="utf-8")
W=re.compile(r"(positive|negative|non-?negative)[\s-]*(semi)?[\s-]*(definite|semi-?definite)|(semi|non)[\s-]*(positive|negative)[\s-]*definite|positive[\s-]*(semi-?)?definiteness|\bP\.?S\.?D\b|\bSPSD\b|\bp\.s\.d|\bvalid (\w+ ){0,2}(kernel|covariance|correlation)|validity of (\w+ ){0,3}(kernel|covariance|correlation)|Mercer|Bochner|Schoenberg|reproducing kernel",re.I)
def f(k):
    fitz.TOOLS.mupdf_display_errors(False); n=0; pg=[]; ex=[]; P=[unicodedata.normalize("NFKC",re.sub(r"\s+"," ",re.sub(r"-\s*\n","",q.get_text()))) for q in fitz.open("pdfs/%03d.pdf"%k)]
    for i,t in enumerate(P):
        # bibliography lines: drop matches close to a year and a venue
        for m in W.finditer(t):
            c=t[max(0,m.start()-120):m.end()+120]
            if re.search(r"arXiv|Proceedings|Journal|Trans\.|pp\.|doi|University Press|Advances in|Conference on",c): continue
            n+=1; pg.append(i+1); ex.append(t[max(0,m.start()-70):m.end()+70])
    return k,n,sorted(set(pg)),ex[:2]
if __name__=="__main__":
    al={int(r[0]):r for r in list(csv.reader(open("coding.csv",encoding="utf-8")))[1:] if r[3]=="yes"}
    with ProcessPoolExecutor(6) as e: R=list(e.map(f,al))
    Z=[r for r in R if r[1]==0]; 
    def w(k,n,z=1.96):
        p=k/n;d=1+z*z/n;c=(p+z*z/2/n)/d;h=z*math.sqrt(p*(1-p)/n+z*z/4/n/n)/d;return f"{k}/{n} = {100*p:.0f} % [{100*(c-h):.0f},{100*(c+h):.0f}]"
    print("never mention validity:",w(len(Z),len(R)))
    for a,b in((1,48),(49,80),(81,147)): s=[r for r in R if a<=r[0]<=b]; print(a,b,w(sum(r[1]==0 for r in s),len(s)))
    for r in Z: print(" ",r[0],al[r[0]][4],al[r[0]][2][:80])
    print("\n1 or 2 mentions:")
    for r in R:
        if 1<=r[1]<=2: print(" ",r[0],al[r[0]][4],r[2],r[3])
