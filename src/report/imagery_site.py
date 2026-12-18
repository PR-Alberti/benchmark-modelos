"""A pagina Imagery do site (#imagery): os modelos avaliados no NSD-Imagery, uma tabela por modelo.

Le results/imagery/ (branch imagery-migrate, docs/PROCEDIMENTO_IMAGERY.md): uma pasta por modelo, com
treino.json e uma subpasta por configuracao (A_vis, A_img, B_vis, B_img) com all_enhancedrecons.csv.
A coluna de percepcao vem de results/tables/<modelo>_all_enhancedrecons.csv, que e a do modelo da main
(os treinos desta branch so tem o retrieval no teste de 1.000 imagens, no treino.json).
"""
import json

from mindeye_ridge import paths

from .fmt import esc, virg

IMAGERY = paths.RESULTS / "imagery"
CONFIGS = [("A_vis", "A · visão"), ("A_img", "A · imagética"), ("B_vis", "B · visão"), ("B_img", "B · imagética")]
GALERIA = IMAGERY / "nsd_imagery_5sess_galeria.png"
RETRIEVAL = ("FwdRetrieval", "BwdRetrieval")


def _csv(caminho):
    if not caminho.exists():
        return {}
    linhas = caminho.read_text(encoding="utf-8").splitlines()[1:]
    return {k: float(v) for k, v in (l.split("\t") for l in linhas if "\t" in l)}


def _valor(v, formato):
    if v is None:
        return '<span class="mudo">—</span>'
    return f"{virg(100 * v, 1)}%" if formato == "pct" else virg(v, 3)


def _tabela(modelo, metricas):
    colunas = [_csv(paths.TABLES / f"{modelo}_all_enhancedrecons.csv")]
    colunas += [_csv(IMAGERY / modelo / c / "all_enhancedrecons.csv") for c, _ in CONFIGS]
    cab = ('<th>Métrica</th><th class="c">Percepção NSD<small>modelo da main</small></th>'
           + "".join(f'<th class="c">{esc(r)}</th>' for _, r in CONFIGS))
    linhas = []
    for m in metricas:
        if not any(m["id"] in c for c in colunas):
            continue
        nome = esc(m["nome"]) + ("" if m["maior"] else " <small>distância: menor é melhor</small>")
        if m["id"] in RETRIEVAL:
            nome += " <small>entre 300 na percepção, entre 6 no imagery</small>"
        celulas = "".join(f'<td class="c">{_valor(c.get(m["id"]), m["fmt"])}</td>' for c in colunas)
        linhas.append(f"<tr><th>{nome}</th>{celulas}</tr>")
    return (f'<div class="rolagem"><table class="tab"><thead><tr>{cab}</tr></thead>'
            f'<tbody>{"".join(linhas)}</tbody></table></div>')


def modelos():
    """As pastas de results/imagery com um treino.json, em ordem de nome."""
    if not IMAGERY.exists():
        return []
    return sorted(p.name for p in IMAGERY.iterdir() if (p / "treino.json").exists())


def monta(metricas):
    """O <section> da pagina, ou "" se nao ha resultados de imagery."""
    lista = modelos()
    if not lista:
        return ""
    metricas = [m for m in metricas if not m["id"].startswith("leg:")]
    secoes, indice = [], []
    for modelo in lista:
        treino = json.loads((IMAGERY / modelo / "treino.json").read_text(encoding="utf-8"))
        ret = treino.get("retrieval") or {}
        ret_txt = ""
        if ret.get("fwd") and ret.get("bwd"):
            ret_txt = (f" O treino desta branch tem, no teste de 1.000 imagens, só o retrieval: "
                       f"{virg(100 * ret['fwd']['media'], 1)}% (Img→cér) e {virg(100 * ret['bwd']['media'], 1)}% "
                       f"(Cér→img).")
        galeria = ""
        if modelo.endswith("_4096blurry") and GALERIA.exists():
            galeria = (f'<a href="../imagery/{GALERIA.name}"><img src="../imagery/{GALERIA.name}" loading="lazy" '
                       f'alt="Reconstruções do NSD-Imagery, {esc(treino.get("rotulo", modelo))}" '
                       f'style="width:100%;height:auto"></a>')
        secoes.append(
            f'<section class="secao" id="imagery-{esc(modelo)}"><header><h2>{esc(treino.get("rotulo", modelo))}</h2>'
            f'<p class="nota"><code>{esc(modelo)}</code>, reconstruções refinadas. As colunas A/B são as quatro '
            f'configurações avaliadas; a de percepção é o mesmo modelo no teste de 1.000 imagens, mas do treino da '
            f'main.{ret_txt}</p></header>{_tabela(modelo, metricas)}{galeria}</section>')
        indice.append(f'<a href="#imagery-{esc(modelo)}">{esc(treino.get("rotulo", modelo))}</a>')
    return f"""
<section class="pagina" id="pag-imagery" data-pag="imagery" aria-label="Imagery">
<div class="leitura">
  <nav class="indice" aria-label="Nesta página"><p class="indice-tit">Nesta página</p>{"".join(indice)}</nav>
  <div class="texto">
    <header class="abertura" id="imagery">
      <h1>Imagética: o modelo de percepção aplicado ao NSD-Imagery</h1>
      <p class="lede">Modelos treinados com 5 sessões de percepção do NSD e aplicados, sem ajuste, à sessão extra do
        NSD-Imagery do subj01. Conjuntos: A, 6 formas simples; B, 5 cenas do NSD e 1 obra de arte. Condições: visão
        (o sujeito vê) e imagética (só imagina). Cada coluna tem 6 amostras, a média das repetições de cada estímulo
        (8 na visão, 16 na imagética).</p>
      <p class="nota">Com 6 estímulos, o acaso no retrieval é 17% (não 0,3%) e cada acerto vale 17 pontos: é uma
        comparação qualitativa, de 1 modelo e 1 semente, sem intervalo de confiança. Procedimento e leitura em
        <code>docs/PROCEDIMENTO_IMAGERY.md</code>; as tabelas, inclusive das reconstruções base, em
        <code>results/imagery/</code>.</p>
    </header>
    {"".join(secoes)}
  </div>
</div>
</section>
"""
