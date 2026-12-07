"""Testes do NSD-Imagery (mindeye_ridge.nsd_imagery): renormalizacao, ordem dos ensaios e selecao.

    cd tests && python -m unittest test_nsd_imagery -v
"""
import unittest

import numpy as np

from mindeye_ridge import nsd_imagery as ni


def desenho_sintetico():
    """12 runs de 40 tempos: em cada run, os ensaios vao de t=2 em diante, um por tempo, colunas em sequencia."""
    d = []
    for tipo, conj in ni.RUNS:
        x = np.zeros((40, 36), dtype=np.uint8)
        if tipo == "vis":
            cols = range(0, 6)
        elif tipo == "img":
            cols = range(ni.COLUNA_IMG[conj], ni.COLUNA_IMG[conj] + 6)
        else:
            cols = range(6, 18)
        for k, c in enumerate(cols):
            x[2 + k, c] = 1
        d.append(x)
    return d


CUES = {"A": list("HRVLPE"), "B": list("WKBCDT"), "C": list("SZMYNF")}


class Zscore(unittest.TestCase):
    def test_media_zero_e_desvio_um_por_voxel(self):
        b = np.random.default_rng(0).normal(5, 3, (50, 7)).astype(np.float32)
        z = ni.zscore_sessao(b)
        np.testing.assert_allclose(z.mean(0), 0, atol=1e-5)
        np.testing.assert_allclose(z.std(0), 1, atol=1e-5)

    def test_voxel_constante_nao_vira_nan(self):
        z = ni.zscore_sessao(np.ones((10, 3), dtype=np.float32))
        self.assertTrue(np.isfinite(z).all())


class TabelaEnsaios(unittest.TestCase):
    def setUp(self):
        self.ensaios = ni.tabela_ensaios(desenho_sintetico(), CUES)

    def test_720_ensaios_nao_cabem_no_sintetico_mas_a_contagem_bate(self):
        # sintetico: 6 ensaios por run de vis/img (9 runs) e 12 por run de atencao (3 runs)
        self.assertEqual(len(self.ensaios), 9 * 6 + 3 * 12)

    def test_ordem_cronologica_por_run(self):
        runs = [e["run"] for e in self.ensaios]
        self.assertEqual(runs, sorted(runs))

    def test_atencao_nao_tem_cue(self):
        self.assertTrue(all(e["cue"] is None for e in self.ensaios if e["tipo"] == "att"))

    def test_ordem_alfabetica_das_cues(self):
        vis_a = [e["cue"] for e in self.ensaios if e["tipo"] == "vis" and e["conjunto"] == "A"]
        self.assertEqual(vis_a, sorted(CUES["A"]))
        img_b = [e["cue"] for e in self.ensaios if e["tipo"] == "img" and e["conjunto"] == "B"]
        self.assertEqual(img_b, sorted(CUES["B"]) * 2)          # duas runs de imagetica por conjunto

    def test_ordem_do_arquivo_de_pares(self):
        e = ni.tabela_ensaios(desenho_sintetico(), CUES, ordem="pares")
        self.assertEqual([x["cue"] for x in e if x["tipo"] == "vis" and x["conjunto"] == "B"], CUES["B"])

    def test_runs_de_imagetica_do_conjunto_usam_suas_colunas(self):
        d = desenho_sintetico()
        self.assertEqual(int(np.argmax(d[8][2 + 0])), ni.COLUNA_IMG["C"])    # run 8 e imagetica do C
        self.assertEqual(int(np.argmax(d[9][2 + 0])), ni.COLUNA_IMG["A"])    # run 9 e a 2a de imagetica do A


class Indices(unittest.TestCase):
    META = [dict(conjunto="A", condicao="vis"), dict(conjunto="A", condicao="img"),
            dict(conjunto="B", condicao="vis"), dict(conjunto="B", condicao="img")]

    def test_filtros(self):
        self.assertEqual(ni.indices(self.META), [0, 1, 2, 3])
        self.assertEqual(ni.indices(self.META, "B"), [2, 3])
        self.assertEqual(ni.indices(self.META, None, "img"), [1, 3])
        self.assertEqual(ni.indices(self.META, "A", "vis"), [0])


if __name__ == "__main__":
    unittest.main()
