"""Population stability index for score distributions, using smoothed counts."""
import math

def psi(reference,current):
    def frequencies(scores):
        bins=[.5]*10
        for score in scores:
            bins[min(9,int(score*10))]+=1
        return [b/sum(bins) for b in bins]
    return sum((x-y)*math.log(x/y) for x,y in zip(frequencies(reference),frequencies(current)))
