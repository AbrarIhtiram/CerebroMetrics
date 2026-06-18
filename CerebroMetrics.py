import yaml, numpy as np, tkinter as tk
from tkinter import filedialog, ttk, messagebox
from scipy.spatial.distance import cdist
import threading
from collections import defaultdict

# ── Constants ────────────────────────────────────────────────────────────────
GROUPS = {
    "Landmark-Adjacent": ["BA","A1_L","A1_R","M1_L","M1_R","AComm"],
    "Mid-Proximal":      ["ICA_L","ICA_R","VA_L","VA_R","PComm_L","PComm_R"],
    "Distal/Branching":  ["A2_L","A2_R","M2_L","M2_R","M3_L","M3_R",
                          "P1_L","P1_R","P2_L","P2_R"],
}
LABEL_TO_GROUP = {l:g for g,ls in GROUPS.items() for l in ls}
DISPLACED_THRESHOLD = 20
PROXIMITY_FACTOR    = 0.6
THRESHOLDS = {
    "Excellent": (0,    2.0),
    "Good":      (2.0,  4.0),
    "Fair":      (4.0,  8.0),
    "Poor":      (8.0,  float("inf")),
}
TORT_LEVELS = {
    "Low":      (1.0,  1.2),
    "Moderate": (1.2,  1.5),
    "High":     (1.5,  2.0),
    "Extreme":  (2.0,  float("inf")),
}

BG   = "#0d1117"
CARD = "#161b22"
CARD2= "#21262d"
ACC  = "#58a6ff"
GRN  = "#3fb950"
YLW  = "#d29922"
RED  = "#f85149"
PRP  = "#bc8cff"
ORG  = "#ffa657"
TXT  = "#e6edf3"
SUB  = "#8b949e"
BRD  = "#30363d"

# ── Accuracy helpers ──────────────────────────────────────────────────────────
def get_label_points(data):
    result = {}
    for snake in data.get("snakes",{}).values():
        label = snake["label"]
        pts = [data["rois"][p]["position"]
               for p in snake.get("points",[]) if p in data.get("rois",{})]
        if pts: result.setdefault(label,[]).extend(pts)
    return {k: np.array(v) for k,v in result.items()}

def clip_to_coverage(A, B):
    diag = np.linalg.norm(A.max(axis=0) - A.min(axis=0))
    threshold = max(diag * PROXIMITY_FACTOR, 15)
    D = cdist(B, A)
    return B[D.min(axis=1) <= threshold]

def compute_metrics(A, B_raw, vx):
    D_raw    = cdist(A, B_raw)
    min_dist = D_raw.min()
    if min_dist > DISPLACED_THRESHOLD:
        return dict(displaced=True, min_dist=min_dist*vx,
                    n_man=len(A), n_gen=len(B_raw))
    B = clip_to_coverage(A, B_raw)
    if len(B) < 3:
        return dict(displaced=True, min_dist=min_dist*vx,
                    n_man=len(A), n_gen=len(B_raw))
    D    = cdist(A, B)
    mnn  = ((np.mean(np.min(D,axis=1))+np.mean(np.min(D,axis=0)))/2)*vx
    h100 = max(np.max(np.min(D,axis=1)),np.max(np.min(D,axis=0)))*vx
    h95  = np.percentile(np.concatenate(
           [np.min(D,axis=1),np.min(D,axis=0)]),95)*vx
    verdict = next(l for l,(lo,hi) in THRESHOLDS.items() if lo<=mnn<hi)
    return dict(displaced=False, mnn=mnn, hd100=h100, hd95=h95,
                verdict=verdict, n_man=len(A), n_gen=len(B_raw),
                n_clipped=len(B), clipped=(len(B)<len(B_raw)))

def analyze(manual_path, generated_path, voxel_size):
    with open(manual_path)    as f: man = yaml.safe_load(f)
    with open(generated_path) as f: gen = yaml.safe_load(f)
    man_pts  = get_label_points(man)
    gen_pts  = get_label_points(gen)
    shared   = sorted(set(man_pts.keys()) & set(gen_pts.keys()))
    only_gen = sorted(set(gen_pts.keys()) - set(man_pts.keys()))
    only_man = sorted(set(man_pts.keys()) - set(gen_pts.keys()))
    results  = {l: compute_metrics(man_pts[l], gen_pts[l], voxel_size)
                for l in shared}
    return results, only_gen, only_man

# ── Tortuosity helpers ────────────────────────────────────────────────────────
def get_ordered_snakes(data):
    """Return list of {label, points} keeping snake order intact."""
    out = []
    for snake in data.get("snakes", {}).values():
        label = snake["label"]
        pts   = [data["rois"][p]["position"]
                 for p in snake.get("points", []) if p in data.get("rois", {})]
        if len(pts) >= 2:
            out.append({"label": label, "pts": np.array(pts)})
    return out

def arc_chord_ratio(pts):
    chord = np.linalg.norm(pts[-1] - pts[0])
    if chord < 1e-6: return 1.0
    arc = sum(np.linalg.norm(pts[i+1]-pts[i]) for i in range(len(pts)-1))
    return arc / chord

def sum_of_angles_per_pt(pts):
    """Mean turning angle per point (degrees) — scale-independent."""
    if len(pts) < 3: return 0.0
    total, count = 0.0, 0
    for i in range(1, len(pts)-1):
        v1 = pts[i]   - pts[i-1]
        v2 = pts[i+1] - pts[i]
        n1, n2 = np.linalg.norm(v1), np.linalg.norm(v2)
        if n1 < 1e-6 or n2 < 1e-6: continue
        cos_a = np.clip(np.dot(v1,v2)/(n1*n2), -1.0, 1.0)
        total += np.degrees(np.arccos(cos_a))
        count += 1
    return total / count if count else 0.0

def path_length_vox(pts):
    return float(sum(np.linalg.norm(pts[i+1]-pts[i]) for i in range(len(pts)-1)))

def tort_level(acr):
    for lvl,(lo,hi) in TORT_LEVELS.items():
        if lo <= acr < hi: return lvl
    return "Extreme"

def compute_tortuosity(yaml_path, voxel_size):
    with open(yaml_path) as f: data = yaml.safe_load(f)
    snakes = get_ordered_snakes(data)
    by_label = defaultdict(list)
    for s in snakes:
        by_label[s["label"]].append(s["pts"])

    results = {}
    for label, snk_list in by_label.items():
        acrs  = [arc_chord_ratio(p)       for p in snk_list]
        soas  = [sum_of_angles_per_pt(p)  for p in snk_list]
        lens  = [path_length_vox(p)*voxel_size for p in snk_list]
        npts  = [len(p)                   for p in snk_list]
        acr   = float(np.mean(acrs))
        results[label] = dict(
            acr      = acr,
            soa      = float(np.mean(soas)),
            length_mm= float(np.mean(lens)),
            n_snakes = len(snk_list),
            n_pts    = int(np.mean(npts)),
            level    = tort_level(acr),
        )
    return results

def correlate_tort_accuracy(tort, acc, vx):
    """
    For each artery present in both dicts, pair ACR with MNN.
    Returns list of (label, acr, mnn) for scatter + pearson r.
    """
    pairs = []
    for label in tort:
        if label not in acc: continue
        r = acc[label]
        if r.get("displaced"): continue
        pairs.append((label, tort[label]["acr"], r["mnn"]))
    return pairs

# ── GUI ───────────────────────────────────────────────────────────────────────
class App(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title("Centerline Accuracy & Tortuosity Analyzer")
        self.configure(bg=BG)
        self.geometry("1180x920")
        self.minsize(960, 700)
        self.manual_path    = tk.StringVar()
        self.generated_path = tk.StringVar()
        self._sort_rev      = False
        self._sort_col      = None
        self._last_results  = {}
        self._last_tort     = {}
        self._last_vx       = 0.6
        self._build_ui()

    # ── Build UI ──────────────────────────────────────────────────────────────
    def _build_ui(self):
        # Header
        hdr = tk.Frame(self, bg=BG)
        hdr.pack(fill="x", padx=28, pady=(20,0))
        tk.Label(hdr, text="Centerline Accuracy & Tortuosity Analyzer",
                 font=("Segoe UI",20,"bold"), fg=TXT, bg=BG).pack(side="left")
        tk.Label(hdr, text="TOF-to-SNAP  •  Quantitative Validation",
                 font=("Segoe UI",10), fg=SUB, bg=BG).pack(
                 side="left", padx=14, pady=8)
        tk.Frame(self, bg=BRD, height=1).pack(fill="x", padx=28, pady=(10,0))

        # File panel
        panel = tk.Frame(self, bg=CARD)
        panel.pack(fill="x", padx=28, pady=12)
        panel.columnconfigure(1, weight=1)

        def file_row(label_text, var, row):
            tk.Label(panel, text=label_text, font=("Segoe UI",10,"bold"),
                     fg=SUB, bg=CARD, width=22, anchor="w").grid(
                     row=row, column=0, padx=(16,8), pady=(10,4), sticky="w")
            e = tk.Entry(panel, textvariable=var, font=("Segoe UI",10),
                         fg=TXT, bg=CARD2, insertbackground=TXT, relief="flat",
                         highlightthickness=1, highlightbackground=BRD,
                         highlightcolor=ACC)
            e.grid(row=row, column=1, sticky="ew", padx=(0,8),
                   pady=(10,4), ipady=5)
            tk.Button(panel, text="Browse…", font=("Segoe UI",9),
                      fg=TXT, bg=CARD2, activebackground=ACC,
                      activeforeground=TXT, relief="flat", cursor="hand2",
                      padx=12, pady=4,
                      command=lambda v=var: self._browse(v)).grid(
                      row=row, column=2, padx=(0,16), pady=(10,4))

        file_row("Manual SNAP model",    self.manual_path,    0)
        file_row("Generated SNAP model", self.generated_path, 1)

        # Bottom row: voxel + run
        bot = tk.Frame(panel, bg=CARD)
        bot.grid(row=2, column=0, columnspan=3, sticky="ew",
                 padx=16, pady=(4,12))
        tk.Label(bot, text="Voxel size (mm):", font=("Segoe UI",10,"bold"),
                 fg=SUB, bg=CARD).pack(side="left")
        self._vox_cb = ttk.Combobox(
            bot, values=["0.5","0.6","0.7","0.8","Custom"],
            width=8, font=("Segoe UI",10))
        self._vox_cb.set("0.6")
        self._vox_cb.pack(side="left", padx=(8,12))
        self._vox_entry = tk.Entry(
            bot, font=("Segoe UI",10), width=7, fg=TXT, bg=CARD2,
            insertbackground=TXT, relief="flat", highlightthickness=1,
            highlightbackground=BRD, highlightcolor=ACC)
        self._vox_entry.insert(0,"0.6")
        self._vox_cb.bind("<<ComboboxSelected>>", self._on_vox)
        tk.Label(bot, text="(check NIfTI header for exact value)",
                 font=("Segoe UI",9,"italic"), fg="#484f58",
                 bg=CARD).pack(side="left", padx=(0,20))
        self._run_btn = tk.Button(
            bot, text="▶  Run Analysis",
            font=("Segoe UI",11,"bold"), fg="white", bg=ACC,
            activebackground="#1f6feb", activeforeground="white",
            relief="flat", cursor="hand2", padx=22, pady=6,
            command=self._run)
        self._run_btn.pack(side="right")

        # Status
        self._status = tk.Label(
            self, text="Select both YAML files and click Run",
            font=("Segoe UI",10), fg=SUB, bg=BG)
        self._status.pack(pady=(2,4))

        # Summary cards
        self._sum_frame = tk.Frame(self, bg=BG)
        self._sum_frame.pack(fill="x", padx=28, pady=(0,8))
        self._sum_labels = {}
        cards = [
            ("grade",     "Overall Grade",      "—", TXT),
            ("prox_mnn",  "Proximal Mean NND",  "—", GRN),
            ("prox_hd95", "Proximal HD95",       "—", GRN),
            ("med_mnn",   "Median MNN (all)",    "—", ACC),
            ("n_ok",      "Well-Aligned",        "—", GRN),
            ("n_disp",    "Displaced",           "—", RED),
            ("corr_r",    "Tortuosity–MNN r",    "—", PRP),
        ]
        for i,(key,label,init,color) in enumerate(cards):
            c = tk.Frame(self._sum_frame, bg=CARD, padx=12, pady=8)
            c.grid(row=0, column=i, sticky="nsew", padx=3)
            self._sum_frame.columnconfigure(i, weight=1)
            vl = tk.Label(c, text=init,
                          font=("Segoe UI",16,"bold"), fg=color, bg=CARD)
            vl.pack()
            tk.Label(c, text=label, font=("Segoe UI",8),
                     fg=SUB, bg=CARD).pack()
            self._sum_labels[key] = (vl, color)

        # Notebook: Accuracy | Tortuosity | Correlation
        nb_frame = tk.Frame(self, bg=BG)
        nb_frame.pack(fill="both", expand=True, padx=28, pady=(4,0))

        style = ttk.Style()
        style.theme_use("clam")
        style.configure("TNotebook", background=BG, borderwidth=0)
        style.configure("TNotebook.Tab", background=CARD2, foreground=SUB,
                         font=("Segoe UI",10,"bold"), padding=(16,6))
        style.map("TNotebook.Tab",
                  background=[("selected", CARD)],
                  foreground=[("selected", TXT)])
        style.configure("Treeview", background=CARD, fieldbackground=CARD,
                         foreground=TXT, rowheight=28, font=("Segoe UI",10),
                         borderwidth=0)
        style.configure("Treeview.Heading", background=CARD2, foreground=SUB,
                         font=("Segoe UI",10,"bold"), relief="flat")
        style.map("Treeview",
                  background=[("selected","#2d4a7a")],
                  foreground=[("selected",TXT)])

        self._nb = ttk.Notebook(nb_frame)
        self._nb.pack(fill="both", expand=True)

        # ── Tab 1: Accuracy ───────────────────────────────────────────────────
        acc_tab = tk.Frame(self._nb, bg=BG)
        self._nb.add(acc_tab, text="  📊  Accuracy  ")

        # Export toolbar
        toolbar = tk.Frame(acc_tab, bg=BG)
        toolbar.pack(fill="x", pady=(6,4))
        tk.Label(toolbar, text="Export:", font=("Segoe UI",9,"bold"),
                 fg=SUB, bg=BG).pack(side="left")
        btn_s = dict(font=("Segoe UI",9), fg=TXT, bg=CARD2,
                     activebackground=ACC, activeforeground=TXT,
                     relief="flat", cursor="hand2", padx=10, pady=4)
        tk.Button(toolbar, text="📋  Copy (Tab)",   **btn_s,
                  command=lambda: self._export("clipboard_tsv")).pack(side="left", padx=(6,4))
        tk.Button(toolbar, text="📋  Copy (CSV)",   **btn_s,
                  command=lambda: self._export("clipboard_csv")).pack(side="left", padx=4)
        tk.Button(toolbar, text="💾  Save CSV…",    **btn_s,
                  command=lambda: self._export("save_csv")).pack(side="left", padx=4)
        tk.Button(toolbar, text="💾  Save TSV…",    **btn_s,
                  command=lambda: self._export("save_tsv")).pack(side="left", padx=4)
        self._export_scope = tk.StringVar(value="artery")
        tk.Label(toolbar, text="  Include:", font=("Segoe UI",9),
                 fg=SUB, bg=BG).pack(side="left", padx=(12,4))
        for val, txt in [("artery","Per-artery"),("summary","Summary"),("both","Both")]:
            tk.Radiobutton(toolbar, text=txt, variable=self._export_scope,
                           value=val, font=("Segoe UI",9), fg=TXT, bg=BG,
                           selectcolor=CARD2, activebackground=BG,
                           activeforeground=TXT).pack(side="left", padx=3)

        # Legend
        leg = tk.Frame(acc_tab, bg=BG)
        leg.pack(fill="x", pady=(0,4))
        for color,label in [(GRN,"Landmark-Adjacent"),(ACC,"Mid-Proximal"),
                             (YLW,"Distal/Branching"),(RED,"Displaced"),
                             (GRN,"Excellent"),(ACC,"Good"),(YLW,"Fair"),(RED,"Poor")]:
            tk.Label(leg, text="●", fg=color, bg=BG, font=("Segoe UI",10)).pack(side="left")
            tk.Label(leg, text=f" {label}   ", fg=SUB, bg=BG,
                     font=("Segoe UI",9)).pack(side="left")

        # Accuracy tree
        acc_tree_frame = tk.Frame(acc_tab, bg=BG)
        acc_tree_frame.pack(fill="both", expand=True)
        acc_tree_frame.columnconfigure(0, weight=1)
        acc_tree_frame.rowconfigure(0, weight=1)

        acc_cols = ("artery","group","n_man","n_gen","mnn","hd100","hd95","verdict","notes")
        self._acc_tree = ttk.Treeview(acc_tree_frame, columns=acc_cols,
                                       show="headings", selectmode="extended")
        acc_hdrs = [("artery","Artery",90),("group","Group",128),
                    ("n_man","Manual pts",85),("n_gen","Gen pts",75),
                    ("mnn","MNN (mm)",88),("hd100","HD100 (mm)",93),
                    ("hd95","HD95 (mm)",88),("verdict","Accuracy",86),
                    ("notes","Notes",190)]
        for col,head,w in acc_hdrs:
            self._acc_tree.heading(col, text=head,
                                    command=lambda c=col: self._sort_acc(c))
            self._acc_tree.column(col, width=w, anchor="center", stretch=True)

        vsb1 = ttk.Scrollbar(acc_tree_frame, orient="vertical",
                               command=self._acc_tree.yview)
        self._acc_tree.configure(yscrollcommand=vsb1.set)
        self._acc_tree.grid(row=0, column=0, sticky="nsew")
        vsb1.grid(row=0, column=1, sticky="ns")

        # Context menu
        self._ctx = tk.Menu(self, tearoff=0, bg=CARD2, fg=TXT,
                             activebackground=ACC, activeforeground=TXT,
                             font=("Segoe UI",10))
        self._ctx.add_command(label="📋  Copy selected (Tab)",
                               command=lambda: self._copy_selected("tsv"))
        self._ctx.add_command(label="📋  Copy selected (CSV)",
                               command=lambda: self._copy_selected("csv"))
        self._ctx.add_separator()
        self._ctx.add_command(label="📋  Copy all (Tab)",
                               command=lambda: self._export("clipboard_tsv"))
        self._acc_tree.bind("<Button-3>", self._show_ctx)
        self._acc_tree.bind("<Control-c>", lambda e: self._copy_selected("tsv"))

        # Acc tree tags
        for tag,fg in [("Landmark-Adjacent",GRN),("Mid-Proximal",ACC),
                        ("Distal/Branching",YLW),("displaced",RED),
                        ("group_mean","#484f58"),("summary_row",YLW),
                        ("Excellent",GRN),("Good","#79c0ff"),("Fair",YLW),("Poor",RED)]:
            kw = {"foreground": fg}
            if tag == "group_mean":  kw["font"] = ("Segoe UI",9,"italic")
            if tag == "summary_row": kw["font"] = ("Segoe UI",10,"bold")
            self._acc_tree.tag_configure(tag, **kw)

        # Interpretation
        self._interp_frame = tk.Frame(acc_tab, bg=CARD)
        self._interp_frame.pack(fill="x", pady=(6,0))
        self._interp_lbl = tk.Label(
            self._interp_frame, text="",
            font=("Segoe UI",10), fg=SUB, bg=CARD,
            wraplength=1060, justify="left", anchor="w", padx=14, pady=8)
        self._interp_lbl.pack(fill="x")

        # ── Tab 2: Tortuosity ─────────────────────────────────────────────────
        tort_tab = tk.Frame(self._nb, bg=BG)
        self._nb.add(tort_tab, text="  🌀  Tortuosity  ")

        # Tortuosity export toolbar
        tort_toolbar = tk.Frame(tort_tab, bg=BG)
        tort_toolbar.pack(fill="x", pady=(6,4))
        tk.Label(tort_toolbar, text="Export:", font=("Segoe UI",9,"bold"),
                 fg=SUB, bg=BG).pack(side="left")
        tk.Button(tort_toolbar, text="📋  Copy (Tab)", **btn_s,
                  command=lambda: self._export_tort("clipboard_tsv")).pack(side="left", padx=(6,4))
        tk.Button(tort_toolbar, text="📋  Copy (CSV)", **btn_s,
                  command=lambda: self._export_tort("clipboard_csv")).pack(side="left", padx=4)
        tk.Button(tort_toolbar, text="💾  Save CSV…",  **btn_s,
                  command=lambda: self._export_tort("save_csv")).pack(side="left", padx=4)

        # Tortuosity legend
        tort_leg = tk.Frame(tort_tab, bg=BG)
        tort_leg.pack(fill="x", pady=(0,4))
        for color,label in [(GRN,"Low ACR<1.2"),(YLW,"Moderate 1.2–1.5"),
                             (ORG,"High 1.5–2.0"),(RED,"Extreme ACR>2.0")]:
            tk.Label(tort_leg, text="●", fg=color, bg=BG,
                     font=("Segoe UI",10)).pack(side="left")
            tk.Label(tort_leg, text=f" {label}   ", fg=SUB, bg=BG,
                     font=("Segoe UI",9)).pack(side="left")
        tk.Label(tort_leg,
                 text="  ACR = Arc-Chord Ratio  |  SOA = Mean Turning Angle per point (°)",
                 font=("Segoe UI",9,"italic"), fg="#484f58", bg=BG).pack(side="left")

        # Tortuosity tree
        tort_tree_frame = tk.Frame(tort_tab, bg=BG)
        tort_tree_frame.pack(fill="both", expand=True)
        tort_tree_frame.columnconfigure(0, weight=1)
        tort_tree_frame.rowconfigure(0, weight=1)

        tort_cols = ("artery","group","n_snakes","n_pts","acr","soa",
                     "length_mm","level","mnn_ref")
        self._tort_tree = ttk.Treeview(tort_tree_frame, columns=tort_cols,
                                        show="headings", selectmode="browse")
        tort_hdrs = [("artery","Artery",90),("group","Group",128),
                     ("n_snakes","Snakes",70),("n_pts","Pts/snake",80),
                     ("acr","ACR",80),("soa","SOA (°/pt)",90),
                     ("length_mm","Length (mm)",100),("level","Tortuosity",100),
                     ("mnn_ref","Accuracy MNN",100)]
        for col,head,w in tort_hdrs:
            self._tort_tree.heading(col, text=head,
                                     command=lambda c=col: self._sort_tort(c))
            self._tort_tree.column(col, width=w, anchor="center", stretch=True)

        vsb2 = ttk.Scrollbar(tort_tree_frame, orient="vertical",
                               command=self._tort_tree.yview)
        self._tort_tree.configure(yscrollcommand=vsb2.set)
        self._tort_tree.grid(row=0, column=0, sticky="nsew")
        vsb2.grid(row=0, column=1, sticky="ns")

        for tag,fg in [("Low",GRN),("Moderate",YLW),("High",ORG),("Extreme",RED),
                        ("tort_mean","#484f58")]:
            kw = {"foreground": fg}
            if tag == "tort_mean": kw["font"] = ("Segoe UI",9,"italic")
            self._tort_tree.tag_configure(tag, **kw)

        # Tortuosity summary
        self._tort_summary = tk.Label(
            tort_tab, text="",
            font=("Segoe UI",10), fg=SUB, bg=CARD,
            wraplength=1060, justify="left", anchor="w", padx=14, pady=8)
        self._tort_summary.pack(fill="x", pady=(6,0))

        # ── Tab 3: Correlation ────────────────────────────────────────────────
        corr_tab = tk.Frame(self._nb, bg=BG)
        self._nb.add(corr_tab, text="  📈  Tortuosity × Accuracy  ")

        # Correlation tree
        corr_top = tk.Frame(corr_tab, bg=BG)
        corr_top.pack(fill="both", expand=True, pady=(8,0))
        corr_top.columnconfigure(0, weight=1)
        corr_top.rowconfigure(0, weight=1)

        corr_cols = ("artery","group","acr","tort_level","mnn","verdict","gap")
        self._corr_tree = ttk.Treeview(corr_top, columns=corr_cols,
                                        show="headings", selectmode="browse")
        corr_hdrs = [("artery","Artery",100),("group","Group",130),
                     ("acr","ACR (tortuosity)",130),("tort_level","Tortuosity Level",120),
                     ("mnn","MNN (mm)",100),("verdict","Accuracy",100),
                     ("gap","High Tort + Poor Acc?",160)]
        for col,head,w in corr_hdrs:
            self._corr_tree.heading(col, text=head,
                                     command=lambda c=col: self._sort_corr(c))
            self._corr_tree.column(col, width=w, anchor="center", stretch=True)

        vsb3 = ttk.Scrollbar(corr_top, orient="vertical",
                               command=self._corr_tree.yview)
        self._corr_tree.configure(yscrollcommand=vsb3.set)
        self._corr_tree.grid(row=0, column=0, sticky="nsew")
        vsb3.grid(row=0, column=1, sticky="ns")

        for tag,fg in [("flag",RED),("ok",GRN),("mid",YLW),
                        ("corr_summary",PRP)]:
            kw = {"foreground": fg}
            if tag == "corr_summary": kw["font"] = ("Segoe UI",10,"bold")
            self._corr_tree.tag_configure(tag, **kw)

        # Correlation text panel
        self._corr_panel = tk.Label(
            corr_tab, text="Run analysis to see tortuosity–accuracy correlation.",
            font=("Segoe UI",10), fg=SUB, bg=CARD,
            wraplength=1060, justify="left", anchor="w", padx=14, pady=12)
        self._corr_panel.pack(fill="x", pady=(8,0))

        # ASCII scatter
        self._scatter_frame = tk.Frame(corr_tab, bg=CARD)
        self._scatter_frame.pack(fill="x", pady=(4,12))
        self._scatter_lbl = tk.Label(
            self._scatter_frame, text="",
            font=("Courier New",9), fg=GRN, bg=CARD,
            justify="left", anchor="w", padx=14, pady=8)
        self._scatter_lbl.pack(fill="x")

    # ── Helpers ───────────────────────────────────────────────────────────────
    def _browse(self, var):
        p = filedialog.askopenfilename(
            filetypes=[("YAML files","*.yaml *.yml"),("All files","*.*")])
        if p: var.set(p)

    def _on_vox(self, _):
        if self._vox_cb.get() == "Custom":
            self._vox_entry.pack(side="left", padx=(0,8))
        else:
            self._vox_entry.pack_forget()

    def _get_voxel(self):
        v = self._vox_cb.get()
        try: return float(self._vox_entry.get() if v=="Custom" else v)
        except: return 0.6

    def _set_status(self, msg, color=SUB):
        self._status.config(text=msg, fg=color); self.update_idletasks()

    def _su(self, key, val, color=None):
        lbl, default_color = self._sum_labels[key]
        lbl.config(text=val, fg=color or default_color)

    def _show_ctx(self, event):
        try: self._ctx.tk_popup(event.x_root, event.y_root)
        finally: self._ctx.grab_release()

    # ── Sorting ───────────────────────────────────────────────────────────────
    def _sort_tree(self, tree, col, numeric_cols):
        items = [(tree.set(k,col),k) for k in tree.get_children()]
        def key(x):
            if col in numeric_cols:
                try: return float(x[0].replace("mm","").replace("°","").strip())
                except: return 9999
            return x[0]
        items.sort(key=key, reverse=self._sort_rev)
        for i,(_,k) in enumerate(items): tree.move(k,"",i)
        self._sort_rev = not self._sort_rev

    def _sort_acc(self, col):
        self._sort_tree(self._acc_tree, col,
                        {"n_man","n_gen","mnn","hd100","hd95"})
    def _sort_tort(self, col):
        self._sort_tree(self._tort_tree, col,
                        {"n_snakes","n_pts","acr","soa","length_mm"})
    def _sort_corr(self, col):
        self._sort_tree(self._corr_tree, col, {"acr","mnn"})

    # ── Export accuracy ───────────────────────────────────────────────────────
    COLS_DISPLAY  = ("Artery","Group","Manual pts","Generated pts",
                     "MNN (mm)","HD100 (mm)","HD95 (mm)","Accuracy","Notes")
    COLS_INTERNAL = ("artery","group","n_man","n_gen",
                     "mnn","hd100","hd95","verdict","notes")

    def _rows_to_text(self, item_ids, sep, tree=None):
        t = tree or self._acc_tree
        cols = self.COLS_INTERNAL
        hdrs = self.COLS_DISPLAY
        lines = [sep.join(hdrs)]
        for iid in item_ids:
            lines.append(sep.join(t.set(iid,c) for c in cols))
        return "\n".join(lines)

    def _get_export_items(self):
        scope = self._export_scope.get()
        all_i = self._acc_tree.get_children()
        if scope == "summary":
            return [i for i in all_i if self._acc_tree.set(i,"artery").startswith("──")]
        elif scope == "artery":
            return [i for i in all_i
                    if not self._acc_tree.set(i,"artery").startswith(("──","↳"))]
        return list(all_i)

    def _export(self, mode):
        items = self._get_export_items()
        if not items:
            messagebox.showinfo("Nothing to export","Run the analysis first."); return
        sep = "\t" if "tsv" in mode else ","
        if "clipboard" in mode:
            self.clipboard_clear()
            self.clipboard_append(self._rows_to_text(items, sep))
            self._set_status(f"✓  {len(items)} rows copied to clipboard.", GRN)
        else:
            ext = "tsv" if "tsv" in mode else "csv"
            path = filedialog.asksaveasfilename(
                defaultextension=f".{ext}",
                filetypes=[(f"{ext.upper()}","*."+ext),("All","*.*")],
                initialfile=f"centerline_accuracy.{ext}")
            if not path: return
            with open(path,"w",newline="") as f:
                f.write(self._rows_to_text(items, sep))
            self._set_status(f"✓  Saved to {path}", GRN)

    def _copy_selected(self, fmt):
        sel = self._acc_tree.selection()
        sep = "\t" if fmt=="tsv" else ","
        if not sel:
            self._export("clipboard_tsv" if fmt=="tsv" else "clipboard_csv"); return
        self.clipboard_clear()
        self.clipboard_append(self._rows_to_text(sel, sep))
        self._set_status(f"✓  {len(sel)} row(s) copied.", GRN)

    def _export_tort(self, mode):
        items = self._tort_tree.get_children()
        if not items:
            messagebox.showinfo("Nothing to export","Run the analysis first."); return
        cols_i = ("artery","group","n_snakes","n_pts","acr","soa","length_mm","level","mnn_ref")
        cols_d = ("Artery","Group","Snakes","Pts/snake","ACR","SOA(°/pt)",
                  "Length(mm)","Tortuosity Level","Accuracy MNN")
        sep = "\t" if "tsv" in mode else ","
        lines = [sep.join(cols_d)]
        for iid in items:
            lines.append(sep.join(self._tort_tree.set(iid,c) for c in cols_i))
        text = "\n".join(lines)
        if "clipboard" in mode:
            self.clipboard_clear(); self.clipboard_append(text)
            self._set_status("✓  Tortuosity table copied to clipboard.", GRN)
        else:
            path = filedialog.asksaveasfilename(
                defaultextension=".csv",
                filetypes=[("CSV","*.csv"),("All","*.*")],
                initialfile="centerline_tortuosity.csv")
            if not path: return
            with open(path,"w",newline="") as f: f.write(text)
            self._set_status(f"✓  Saved to {path}", GRN)

    # ── Run ───────────────────────────────────────────────────────────────────
    def _run(self):
        m = self.manual_path.get().strip()
        g = self.generated_path.get().strip()
        if not m or not g:
            self._set_status("⚠  Select both files first.", YLW); return
        self._run_btn.config(state="disabled")
        self._set_status("Computing…", ACC)
        vx = self._get_voxel()
        self._last_vx = vx
        threading.Thread(target=self._compute, args=(m,g,vx), daemon=True).start()

    def _compute(self, m, g, vx):
        try:
            acc_results, only_gen, only_man = analyze(m, g, vx)
            tort_results = compute_tortuosity(m, vx)   # tortuosity on manual model
            self._last_results = acc_results
            self._last_tort    = tort_results
            self.after(0, lambda: self._populate(
                acc_results, tort_results, only_gen, only_man, vx))
        except Exception as e:
            self.after(0, lambda: (
                self._set_status(f"Error: {e}", RED),
                self._run_btn.config(state="normal")))

    # ── Populate ──────────────────────────────────────────────────────────────
    def _populate(self, acc, tort, only_gen, only_man, vx):
        # clear all trees
        for t in (self._acc_tree, self._tort_tree, self._corr_tree):
            for row in t.get_children(): t.delete(row)

        self._populate_accuracy(acc, only_gen, only_man, vx)
        self._populate_tortuosity(tort, acc, vx)
        self._populate_correlation(tort, acc, vx)

        total = sum(1 for r in acc.values() if not r.get("displaced")) + \
                sum(1 for r in acc.values() if r.get("displaced"))
        self._set_status(
            f"✓  Done — {total} arteries  |  "
            f"Right-click or use Export buttons to copy data  |  "
            f"See Tortuosity & Correlation tabs for full analysis",
            GRN)
        self._run_btn.config(state="normal")

    # ── Accuracy tab ──────────────────────────────────────────────────────────
    def _populate_accuracy(self, results, only_gen, only_man, vx):
        PROX = GROUPS["Landmark-Adjacent"] + GROUPS["Mid-Proximal"]
        all_mnn, all_hd95, prox_mnn, prox_hd95 = [], [], [], []
        n_ok = n_disp = 0
        sfx = "mm"

        for group_name, labels in GROUPS.items():
            valid = [l for l in labels if l in results]
            if not valid: continue
            grp_mnn, grp_h100, grp_hd95 = [], [], []

            for l in valid:
                r = results[l]
                group = LABEL_TO_GROUP.get(l, group_name)
                if r.get("displaced"):
                    notes = (f"No spatial overlap — "
                             f"nearest {r['min_dist']:.1f}mm away. Re-trace needed.")
                    self._acc_tree.insert("","end", values=(
                        l,group,r['n_man'],r['n_gen'],"—","—","—","Displaced",notes),
                        tags=("displaced",))
                    n_disp += 1
                else:
                    notes = (f"Clipped {r['n_gen']}→{r['n_clipped']} pts "
                             f"(TOF has more distal coverage)"
                             if r.get("clipped") else "Full overlap")
                    tag = r["verdict"]
                    self._acc_tree.insert("","end", values=(
                        l,group,r["n_man"],r["n_gen"],
                        f"{r['mnn']:.2f}{sfx}",
                        f"{r['hd100']:.2f}{sfx}",
                        f"{r['hd95']:.2f}{sfx}",
                        r["verdict"],notes), tags=(tag,))
                    grp_mnn.append(r["mnn"]); grp_h100.append(r["hd100"])
                    grp_hd95.append(r["hd95"])
                    all_mnn.append(r["mnn"]); all_hd95.append(r["hd95"])
                    if l in PROX:
                        prox_mnn.append(r["mnn"]); prox_hd95.append(r["hd95"])
                    n_ok += 1

            if grp_mnn:
                gm,gh,gh9 = np.mean(grp_mnn),np.mean(grp_h100),np.mean(grp_hd95)
                self._acc_tree.insert("","end", values=(
                    f"↳ {group_name} mean","","","",
                    f"{gm:.2f}{sfx}",f"{gh:.2f}{sfx}",f"{gh9:.2f}{sfx}","",""),
                    tags=("group_mean",))

        if only_gen:
            self._acc_tree.insert("","end", values=(
                "Generated only","Extra","—",", ".join(only_gen),
                "—","—","—","N/A","Present in generated, not in manual"),
                tags=("group_mean",))
        if only_man:
            self._acc_tree.insert("","end", values=(
                "Manual only","Missing",", ".join(only_man),"—",
                "—","—","—","N/A","In manual, not generated"),
                tags=("displaced",))
        if all_mnn:
            self._acc_tree.insert("","end", values=(
                "── OVERALL MEAN ──","","","",
                f"{np.mean(all_mnn):.2f}{sfx}","—",
                f"{np.mean(all_hd95):.2f}{sfx}","",""), tags=("summary_row",))
        if prox_mnn:
            self._acc_tree.insert("","end", values=(
                "── PROXIMAL MEAN ──","","","",
                f"{np.mean(prox_mnn):.2f}{sfx}","—",
                f"{np.mean(prox_hd95):.2f}{sfx}","",""), tags=("summary_row",))

        if prox_mnn:
            pm = np.mean(prox_mnn)
            self._su("prox_mnn",  f"{pm:.2f}mm")
            self._su("prox_hd95", f"{np.mean(prox_hd95):.2f}mm")
            grade = ("Excellent ★★★" if pm<2 else "Good ★★☆" if pm<4
                     else "Fair ★☆☆" if pm<8 else "Poor ☆☆☆")
            gc    = GRN if pm<2 else ACC if pm<4 else YLW if pm<8 else RED
            self._su("grade", grade, gc)
        if all_mnn:
            self._su("med_mnn", f"{np.median(all_mnn):.2f}mm")
        self._su("n_ok",   str(n_ok))
        self._su("n_disp", str(n_disp))

        interp = self._build_interpretation(all_mnn, prox_mnn, prox_hd95, n_ok, n_disp)
        self._interp_lbl.config(text=interp, fg=TXT)

    def _build_interpretation(self, all_mnn, prox_mnn, prox_hd95, n_ok, n_disp):
        lines = []
        if prox_mnn:
            pm = np.mean(prox_mnn)
            if pm<2: lines.append(f"✅ Proximal: EXCELLENT — Mean NND {pm:.2f}mm, comparable to inter-rater variability.")
            elif pm<4: lines.append(f"🟡 Proximal: GOOD — Mean NND {pm:.2f}mm, within clinically acceptable range.")
            else: lines.append(f"🔴 Proximal: FAIR/POOR — Mean NND {pm:.2f}mm, significant misalignment.")
        if n_disp:
            lines.append(f"⚠️ {n_disp} group(s) DISPLACED — known affine limitation in tortuous distal vessels.")
        if all_mnn:
            lines.append(f"📊 Median MNN (all): {np.median(all_mnn):.2f}mm. 'Clipped' = TOF has more distal coverage; only overlapping region compared.")
        return "   |   ".join(lines)

    # ── Tortuosity tab ────────────────────────────────────────────────────────
    def _populate_tortuosity(self, tort, acc, vx):
        all_acr = []
        for group_name, labels in GROUPS.items():
            valid = [l for l in labels if l in tort]
            if not valid: continue
            grp_acr = []
            for l in valid:
                t = tort[l]
                group = LABEL_TO_GROUP.get(l, group_name)
                mnn_ref = "—"
                if l in acc and not acc[l].get("displaced"):
                    mnn_ref = f"{acc[l]['mnn']:.2f}mm"
                tag = t["level"]
                self._tort_tree.insert("","end", values=(
                    l, group, t["n_snakes"], t["n_pts"],
                    f"{t['acr']:.3f}", f"{t['soa']:.1f}°",
                    f"{t['length_mm']:.1f}mm",
                    t["level"], mnn_ref), tags=(tag,))
                grp_acr.append(t["acr"]); all_acr.append(t["acr"])
            if grp_acr:
                self._tort_tree.insert("","end", values=(
                    f"↳ {group_name} mean","","","",
                    f"{np.mean(grp_acr):.3f}","","","",""), tags=("tort_mean",))

        if not all_acr:
            return
        mean_acr = np.mean(all_acr)
        high_tort = [l for l,t in tort.items() if t["acr"] >= 1.5]
        summary = (
            f"📐 Mean ACR across all arteries: {mean_acr:.3f}  |  "
            f"High/Extreme tortuosity arteries: {', '.join(high_tort) if high_tort else 'none'}  |  "
            f"ACR = 1.0 means perfectly straight; higher = more tortuous.  "
            f"Values above 1.5 are where the affine transform typically struggles."
        )
        self._tort_summary.config(text=summary, fg=TXT)

    # ── Correlation tab ───────────────────────────────────────────────────────
    def _populate_correlation(self, tort, acc, vx):
        pairs = correlate_tort_accuracy(tort, acc, vx)
        if len(pairs) < 3:
            self._corr_panel.config(
                text="Not enough overlapping arteries to compute correlation.",
                fg=SUB)
            return

        acr_vals = np.array([p[1] for p in pairs])
        mnn_vals = np.array([p[2] for p in pairs])

        # Pearson r
        r = float(np.corrcoef(acr_vals, mnn_vals)[0,1])
        self._su("corr_r", f"{r:+.3f}", PRP)

        # Populate correlation tree
        for label, acr, mnn in sorted(pairs, key=lambda x: -x[1]):
            group    = LABEL_TO_GROUP.get(label, "—")
            t_lvl    = tort[label]["level"]
            verdict  = acc[label]["verdict"] if label in acc and not acc[label].get("displaced") else "—"
            # Flag: high tortuosity AND poor/fair accuracy
            is_flag  = (acr >= 1.5 and verdict in ("Poor","Fair"))
            gap_txt  = "⚠ YES — high tortuosity + poor alignment" if is_flag else "No"
            tag      = "flag" if is_flag else ("ok" if verdict=="Excellent" else "mid")
            self._corr_tree.insert("","end", values=(
                label, group, f"{acr:.3f}", t_lvl,
                f"{mnn:.2f}mm", verdict, gap_txt), tags=(tag,))

        # Summary row
        self._corr_tree.insert("","end", values=(
            f"── Pearson r = {r:+.3f} ──",
            f"n={len(pairs)} arteries","","","","",""),
            tags=("corr_summary",))

        # Interpretation
        if r > 0.5:
            interp_txt = (f"Strong positive correlation (r={r:+.3f}): higher tortuosity "
                          f"is associated with larger alignment errors. This supports the "
                          f"paper's claim that the affine method struggles most with "
                          f"tortuous distal vessels.")
        elif r > 0.2:
            interp_txt = (f"Moderate positive correlation (r={r:+.3f}): some tendency "
                          f"for more tortuous vessels to have larger alignment errors, "
                          f"though other factors also contribute.")
        elif r > -0.2:
            interp_txt = (f"Weak/no correlation (r={r:+.3f}): tortuosity alone does not "
                          f"predict alignment error in this dataset. Displacement errors "
                          f"may be driven by other factors (scale difference, branching).")
        else:
            interp_txt = (f"Negative correlation (r={r:+.3f}): unexpected — "
                          f"check if displaced arteries were excluded correctly.")

        flagged = [(l,acr,mnn) for l,acr,mnn in pairs if acr>=1.5 and acc.get(l,{}).get("verdict") in ("Poor","Fair")]
        if flagged:
            fl_names = ", ".join(l for l,_,_ in flagged)
            interp_txt += f"  |  ⚠ Problem arteries: {fl_names}"

        self._corr_panel.config(text=interp_txt, fg=TXT)

        # ASCII scatter plot
        self._draw_ascii_scatter(acr_vals, mnn_vals, pairs)

    def _draw_ascii_scatter(self, acr_vals, mnn_vals, pairs):
        W, H = 72, 14
        grid = [[" "]*W for _ in range(H)]

        acr_min, acr_max = acr_vals.min(), max(acr_vals.max(), acr_vals.min()+0.01)
        mnn_min, mnn_max = mnn_vals.min(), max(mnn_vals.max(), mnn_vals.min()+0.01)

        def to_xy(acr, mnn):
            x = int((acr - acr_min) / (acr_max - acr_min) * (W-2))
            y = int((1 - (mnn - mnn_min) / (mnn_max - mnn_min)) * (H-2))
            return max(0,min(W-1,x)), max(0,min(H-1,y))

        for label, acr, mnn in pairs:
            x, y = to_xy(acr, mnn)
            grid[y][x] = label[:2]

        lines = []
        lines.append(f"  MNN↑  (Tortuosity ACR → vs Alignment Error MNN →)")
        lines.append(f"  {mnn_max:.1f}mm ┤")
        for row in grid:
            lines.append("        │" + "".join(row))
        lines.append(f"  {mnn_min:.1f}mm ┤")
        lines.append(f"         └{'─'*W}")
        lines.append(f"          ACR: {acr_min:.2f}{' '*int(W/2-4)}→ {acr_max:.2f}")

        self._scatter_lbl.config(text="\n".join(lines))


if __name__ == "__main__":
    App().mainloop()