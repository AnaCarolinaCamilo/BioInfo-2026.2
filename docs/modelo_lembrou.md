# Modelo lembrou × não lembrou (áreas × bandas)

Regressão logística sobre **20 atributos** (4 sub-regiões × 5 bandas) do espectrograma de LFP, avaliada
**deixando um rato de fora**. Vem do notebook `melhorias_lembrou.ipynb` (branch `feat/cnn-explicabilidade`), com as
provas que faltavam: permutação, AUC por rato, régua de condição e controle positivo.

A explicação passo a passo, com código e gráficos, está em
[`notebooks/03_modelos/modelo_lembrou.ipynb`](../notebooks/03_modelos/modelo_lembrou.ipynb). O código fica em
`utils/modelo_lembrou/`.

## Como rodar

Na raiz do repositório:

```bash
python -m utils.modelo_lembrou.dados --baixar   # 1x: baixa as sessões A e T e monta o cache STFT (~10 min)
python -m utils.modelo_lembrou.rodar            # avaliação completa (~6 min, 16 núcleos)
python -m utils.modelo_lembrou.rodar --rapido                       # teste do código (~1 min)
python -m utils.modelo_lembrou.rodar --normalizacao dia             # normaliza pelas sessões A do mesmo dia
python -m utils.modelo_lembrou.rodar --janela-s 3 --excluir R8      # variantes
python -m utils.modelo_lembrou.rodar --normalizacao dia --ate-s 60  # só os primeiros 60 s do teste
python -m utils.modelo_lembrou.rodar --normalizacao dia --excluir-anotadas ambos   # sem sessões com problema anotado
python -m utils.modelo_lembrou.testes_rapidos     # Sim × Não no mesmo dia, teste × amostra, Random Forest
python -m utils.modelo_lembrou.comunicacao        # 1x: coerência teta + acoplamento teta-gama (sinal bruto)
python -m utils.modelo_lembrou.rodar_comunicacao  # avalia os atributos de comunicação entre áreas
```

**Entradas:**
- `dados_sparq_mat/`: `.mat` + máscara do SPARQ das sessões de **amostra (A) e de teste (T)**, baixados por
  `--baixar` (mesmo formato de `utils.sparq_mat`, que baixa só as T);
- `dados/discrimina_por_sessao.xlsx` (rótulos e D2);
- `dados/saida_canais/mapa_canais_mat.csv` (linha do `.mat` → eletrodo);
- opcional: `dados_eletro/dados_sessões_comportamento_acontecimentos.xlsx` (planilha de comportamento; usada para
  excluir sessões com problema anotado e para o lado do objeto novo).

As saídas vão para `saida_modelo_lembrou/` (cache e resultados), que não é versionada.

## Pipeline

| Etapa | O que faz |
|---|---|
| Sessões | 100 sessões **T** com rótulo, 8 ratos. **lembrou = D2 > 0** da sessão |
| Canais | Cada linha do `.mat` vai para o seu eletrodo físico (1–16), pelo mapa; eletrodo não gravado = NaN |
| Limpeza | `noiseMask` do SPARQ: coluna inválida se a janela de 1 s encosta em ruído |
| Representação | STFT Hann 1 s, dB, uma coluna a cada 0,25 s, 1–110 Hz sem 55–65 Hz (cache); o modelo usa **até 95 Hz** |
| Exemplo | Janela de **4 s** (16 colunas) sem ruído e sem sobreposição |
| Normalização | z-score por eletrodo × frequência, sem rótulo. `rato`: todas as sessões T do rato. `dia`: as sessões de amostra (A1–A4) do mesmo rato × condição. `dia_proprio`: as outras sessões T do mesmo dia. Em cada dia só entram os eletrodos gravados em todas as suas sessões |
| Atributos | Média de cada área (DGV 1–6, CA3b 7–8, CA3c 9–10, DGD 11–16) em cada banda (delta, teta, beta, gama baixo, gama alto) |
| Modelo | Imputação (média do treino) → padronização → LogReg (C = 0,1, classes balanceadas) |
| Validação | Rato de fora; nota da sessão = média das janelas |

## Resultados

| Teste | AUC | p |
|---|---|---|
| Normalização por rato (todas as sessões) | 0,63 | 0,049 (embaralhado no rato); 0,083 corrigindo a seleção |
| Normalização pelo dia (sessões A) | 0,52 | 0,31 |
| Tentativas com o dia removido (início da sessão, comunicação entre áreas, sem sessões anotadas, janela de 1 s, Random Forest) | 0,38–0,56 | todas > 0,15 |
| **Sim × Não dentro do mesmo dia** (20 dias) | **0,72** | **0,012** (embaralhado dentro do dia) |

- O resultado da normalização por rato vinha, em boa parte, do **dia da gravação**: cada condição foi gravada num
  dia, e o rótulo varia com a condição (NOR tem 80% de "Sim"). Tirando o dia, cai para o acaso.
- Comparando só sessões do mesmo dia aparece um sinal: mais teta e menos beta nas sessões "Sim", com o mesmo sinal
  nas 8 rodadas. Não é explicado pela ordem da tentativa nem pelo lado do objeto novo.
- **Cuidado:** teta alta com beta baixa também é o padrão do rato explorando, e o D2 depende de exploração. Pode ser
  "explorou mais" e não "lembrou". É um achado exploratório; o próximo passo é alinhar o LFP aos horários de
  exploração de cada objeto.
- Os controles positivos (+6 dB de teta nas sessões "Sim") ficam entre 0,84 e 0,99 em todas as variantes.

## Arquivos (`utils/modelo_lembrou/`)

| Arquivo | Conteúdo |
|---|---|
| `config.py` | Caminhos e parâmetros, fixados antes de rodar |
| `espectro.py` | Leitura do `.mat` e da máscara, STFT e janelas |
| `dados.py` | Download, sessões, rótulos, mapa de canais e cache |
| `atributos.py` | Normalização e atributos área × banda; controle positivo |
| `modelos.py` | R0 (só a condição), M1 (áreas × bandas), M2 (M1 + condição), modelo final e `prever()` |
| `avaliar.py` | Rato de fora, métricas (por sessão, por rato, dentro da condição e do dia), bootstrap e permutações |
| `rodar.py` | Roda tudo e grava `saida_modelo_lembrou/resultados/<data>_<variante>/` |
| `testes_rapidos.py` | Sim × Não no mesmo dia, teste × amostra e Random Forest |
| `anotacoes.py` | Sessões T com problema anotado (comportamento / sinal) na planilha de acontecimentos |
| `comunicacao.py` | Coerência teta entre áreas e acoplamento teta-gama, a partir do sinal bruto |
| `rodar_comunicacao.py` | Avaliação dos atributos de comunicação |

**Atenção:** as normalizações usam sessões (sem rótulo) do rato de teste. Para prever um rato novo, o modelo
precisa de várias sessões dele.
