"""Derive evaluator v2 (R1 checkpoints) from the protocol-v1 evaluator without changing any metric.

usage: python make_eval_v2.py <evaluator_dir> <r1_code_dir>
Writes <evaluator_dir>/gse_eval_v2.py: identical metrics and reference handling; adds the R1 checkpoint loader
(schema gse-r1-checkpoint-v1 -> r1_models.load_r1_checkpoint), --ckpts/--tag options, and eval_v2_* outputs.
"""
import sys
from pathlib import Path

ev, r1 = Path(sys.argv[1]), Path(sys.argv[2])
s = (ev / "gse_eval_v1.py").read_text()


def rep(old, new):
    global s
    assert s.count(old) == 1, (s.count(old), old[:80])
    s = s.replace(old, new)


rep("import heldout_split as HSPL\n", "import heldout_split as HSPL\nsys.path.insert(0, %r)\nimport r1_models\n" % str(r1))
rep("def load_model(path, device):\n    state, ckcfg = GA.load_checkpoint(path)\n",
    "def load_model(path, device):\n"
    "    ck = torch.load(path, map_location='cpu', weights_only=False)\n"
    "    if isinstance(ck, dict) and (ck.get('config') or {}).get('schema') == 'gse-r1-checkpoint-v1':\n"
    "        m, conf = r1_models.load_r1_checkpoint(path); m.to(device).eval(); ph = conf['physical_parameters']\n"
    "        cfg = dict(r1=True, p0=ph['p0'], P_ref=ph['P_ref'], L_ref=ph['L_ref'], T_ref=ph['T_ref'], dtype=torch.float64,\n"
    "                   vn_target=ph['vn_in_target'], U_ref=ph['U_ref'], role=conf['r1']['role']['name'], seed=conf['seed'])\n"
    "        return m, cfg, {'eos_record': conf['records']['eos_record']}\n"
    "    del ck\n"
    "    state, ckcfg = GA.load_checkpoint(path)\n")
rep("    with torch.no_grad(): pt, s = GA.predict_model(m, x, y, tt, cfg, device, 131072)\n",
    "    if cfg.get('r1'):\n"
    "        out_p, out_s = [], []\n"
    "        with torch.no_grad():\n"
    "            for i in range(0, x.size, 131072):\n"
    "                f = lambda v, s_: torch.tensor(v[i:i + 131072] / s_, dtype=torch.float64, device=device).view(-1, 1)\n"
    "                a, b = m(f(x, cfg['L_ref']), f(y, cfg['L_ref']), f(tt, cfg['T_ref']))\n"
    "                out_p.append(a.double().cpu().numpy().ravel()); out_s.append(b.double().cpu().numpy().ravel())\n"
    "        pt, s = np.concatenate(out_p), np.concatenate(out_s)\n"
    "    else:\n"
    "        with torch.no_grad(): pt, s = GA.predict_model(m, x, y, tt, cfg, device, 131072)\n")
rep("    dt = GA.dtype_from_cfg(cfg); Lr, Tr = float(cfg['L_ref']), float(cfg['T_ref'])\n",
    "    dt = cfg['dtype'] if cfg.get('r1') else GA.dtype_from_cfg(cfg); Lr, Tr = float(cfg['L_ref']), float(cfg['T_ref'])\n")
rep("ap.add_argument('--match', default=''); ap.add_argument('--out', default=HERE + '/out'); a = ap.parse_args()",
    "ap.add_argument('--match', default=''); ap.add_argument('--out', default=HERE + '/out')\n"
    "    ap.add_argument('--ckpts', default=''); ap.add_argument('--tag', default=''); a = ap.parse_args()")
rep("    ck = sorted(glob.glob(C['ckpts']));", "    ck = sorted(glob.glob(a.ckpts or C['ckpts']));")
rep("    tag = case + ('_' + re.sub(r'\\W+', '', a.match) if a.match else '') + ('_lim%d' % a.limit if a.limit else '')",
    "    tag = case + ('_' + a.tag if a.tag else '') + ('_' + re.sub(r'\\W+', '', a.match) if a.match else '') + ('_lim%d' % a.limit if a.limit else '')")
rep("(('eval_v1_%s_rows.csv' % tag, rows), ('eval_v1_%s_summary.csv' % tag, summ))",
    "(('eval_v2_%s_rows.csv' % tag, rows), ('eval_v2_%s_summary.csv' % tag, summ))")
(ev / "gse_eval_v2.py").write_text(s)
print("wrote", ev / "gse_eval_v2.py")
