# `modelo/`: lembrou × não lembrou

Regressão logística sobre **20 atributos** (4 sub-regiões × 5 bandas) do espectrograma de LFP, avaliada
**deixando um rato de fora**. A versão em script vem de `melhorias_lembrou.ipynb` (Pedro, branch
`feat/cnn-explicabilidade`), com as provas que faltavam: permutação, AUC por rato, régua de condição e
controle positivo. Resultados em [`resultados/RESUMO.md`](resultados/RESUMO.md).

## Como rodar

Na raiz do repositório:

```bash
uv run python -m modelo.dados      # 1x: .mat + noiseMask -> cache STFT por sessão (~10 min, 101 sessões T)
uv run python -m modelo.rodar      # avaliação completa (~4 min, 16 núcleos)
uv run python -m modelo.rodar --rapido                    # teste do código
uv run python -m modelo.rodar --janela-s 3 --excluir R8   # variantes
uv run python -m modelo.rodar --normalizacao dia          # normaliza pelo dia (sessões A); ver RESUMO
uv run python -m modelo.rodar --normalizacao dia --ate-s 60   # só os primeiros 60 s do teste
uv run python -m modelo.rodar --normalizacao dia --excluir-anotadas ambos   # sem sessões com problema anotado
uv run python -m modelo.testes_rapidos     # Sim × Não no mesmo dia, teste × amostra, Random Forest
uv run python -m modelo.comunicacao        # 1x: coerência teta + acoplamento teta-gama (sinal bruto, ~1 min)
uv run python -m modelo.rodar_comunicacao  # avalia os atributos de comunicação entre áreas
uv run python -m modelo.modelos R9D75T1 R9D75T2 ... --modelo modelo/resultados/<data>/modelo_final.joblib
```

**Entradas:**
- `comparacao_preproc/drive_bruto/` (download com rclone; ver o CONTEXTO §2.5);
- `dados_eletro/discrimina_por_sessao.csv` (rato, cond, trial, d2, lembrou);
- `saida_canais/mapa_canais_mat.csv`.

As duas primeiras não são versionadas.

## Pipeline (padrão do grupo)

| Etapa | O que faz |
|---|---|
| Sessões | 100 sessões **T** com rótulo, 8 ratos. **lembrou = D2 > 0** da sessão |
| Canais | Cada linha do `.mat` vai para o seu eletrodo físico (1–16), pelo mapa; eletrodo não gravado = NaN |
| Limpeza | `noiseMask` do SPARQ: coluna inválida se a janela de 1 s encosta em ruído |
| Representação | STFT Hann 1 s, dB, uma coluna a cada 0,25 s, 1–110 Hz sem 55–65 Hz (cache); o modelo usa **até 95 Hz** |
| Exemplo | Janela de **4 s** (16 colunas) sem ruído e sem sobreposição |
| Normalização | z-score por eletrodo × frequência com **todas as sessões T do rato** (sem rótulo). Variante `dia`: com as **sessões de amostra (A1–A4) do mesmo rato × condição**, o que remove a assinatura do dia de gravação. As sessões A usam o mapa de canais das T do mesmo dia |
| Atributos | Média de cada área (DGV 1–6, CA3b 7–8, CA3c 9–10, DGD 11–16) em cada banda (delta, teta, beta, gama baixo, gama alto) |
| Modelo | Imputação (média do treino) → padronização → LogReg (C = 0,1, classes balanceadas) |
| Validação | Rato de fora; nota da sessão = média das janelas |

**Modelos comparados:**
- **R0:** só a condição;
- **M1:** áreas × bandas (o modelo entregue);
- **M2:** M1 + condição.

**Atenção:** a normalização por rato usa as sessões (sem rótulo) do rato de teste. Para prever um rato novo,
o modelo precisa de **várias sessões dele**.

## Arquivos

| Arquivo | Conteúdo |
|---|---|
| `config.py` | Todos os parâmetros, fixados antes de rodar |
| `dados.py` | Sessões, rótulos, mapa de canais e cache |
| `atributos.py` | Janelas, normalização e atributos área × banda; controle positivo |
| `modelos.py` | R0/M1/M2, modelo final e `prever()` |
| `avaliar.py` | Rato de fora, métricas, bootstrap por rato e permutações |
| `rodar.py` | Roda tudo e grava `resultados/<data>_<variante>/` |
| `testes_rapidos.py` | Sim × Não no mesmo dia (normalização `dia_proprio`), teste × amostra e Random Forest |
| `anotacoes.py` | Sessões T com problema anotado (comportamento / sinal) na planilha de acontecimentos |
| `comunicacao.py` | Coerência teta entre áreas e acoplamento teta-gama, a partir do sinal bruto |
| `rodar_comunicacao.py` | Avaliação dos atributos de comunicação (mesmas métricas e permutações) |
