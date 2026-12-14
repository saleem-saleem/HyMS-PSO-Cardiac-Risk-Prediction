import json

class Doc:
    def __init__(self, prefix=""):
        self.px = prefix
        self.blocks = []
        self.tn = 0
        self.fn = 0
        self.tref = {}
        self.fref = {}

    def h1(self, t): self.blocks.append(dict(type="h1", text=t))
    def h2(self, t): self.blocks.append(dict(type="h2", text=t))
    def h3(self, t): self.blocks.append(dict(type="h3", text=t))
    def p(self, t): self.blocks.append(dict(type="p", text=t))
    def bullet(self, t): self.blocks.append(dict(type="bullet", text=t))

    def tab_id(self, key):
        if key not in self.tref:
            self.tn += 1
            self.tref[key] = self.tn
        return self.tref[key]

    def fig_id(self, key):
        if key not in self.fref:
            self.fn += 1
            self.fref[key] = self.fn
        return self.fref[key]

    def T(self, key):
        return f"Table {self.px}{self.tab_id(key)}"

    def F(self, key):
        return f"Fig. {self.px}{self.fig_id(key)}"

    def table(self, key, caption, header, rows, widths, note=None, font=16):
        n = self.tab_id(key)
        self.blocks.append(dict(type="caption", text=f"**Table {self.px}{n}.** {caption}"))
        self.blocks.append(dict(type="table", header=header, rows=rows, widths=widths, note=note, fontSize=font))

    def figure(self, key, path, caption, width=6.0):
        n = self.fig_id(key)
        self.blocks.append(dict(type="figure", path=path, widthIn=width))
        self.blocks.append(dict(type="caption", text=f"**Fig. {self.px}{n}.** {caption}", keepNext=False))

    def eq(self, key, parts):
        n = self.eq_id(key)
        self.blocks.append(dict(type="eq", parts=parts, num=f"({n})"))

    def eq_id(self, key):
        if not hasattr(self, "eref"):
            self.eref = {}
        if key not in self.eref:
            self.eref[key] = len(self.eref) + 1
        return self.eref[key]

    def E(self, key):
        return f"Eq. ({self.eq_id(key)})"

    def algo(self, key, caption, lines):
        n = self.alg_id(key)
        self.blocks.append(dict(type="caption", text=f"**Algorithm {n}.** {caption}"))
        self.blocks.append(dict(type="algo", lines=lines))

    def alg_id(self, key):
        if not hasattr(self, "aref"):
            self.aref = {}
        if key not in self.aref:
            self.aref[key] = len(self.aref) + 1
        return self.aref[key]

    def save(self, path):
        json.dump(dict(blocks=self.blocks), open(path, "w"), ensure_ascii=False, indent=0)
