import sys
from pathotrain.pathovlm import train as t
if __name__ == "__main__":
    t.FlopCount.COUNTED = 0
    t.main([sys.argv[1]])
