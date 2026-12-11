# Resultados: lembrou × não lembrou (08/12/2026; refeito em 11/12/2026)

> **Correção de 11/12.** A normalização somava a média e o desvio com `sum`. Um eletrodo que faltava em **um** dia
> virava NaN em **todas** as sessões do grupo: na normalização por rato, o R3 e o R5 perdiam CA3b inteiro e o R4
> perdia CA3b e DGD. O notebook do Pedro, de onde o código veio, tem o mesmo problema.
>
> Agora a soma ignora os NaN (contagem por eletrodo) e cada dia usa só os eletrodos gravados em todas as suas
> sessões A e T (`atributos.eletrodos_do_dia`; só o R3 tem dias com conjuntos diferentes). Todas as rodadas foram
> refeitas (`2026-12-11_*`).
>
> - **Normalização por rato:** o M1 cai de 0,70 para **0,63**, e o resultado depende muito do R3 (sem ele, 0,74).
>   O 0,685 do Pedro não se reproduz mais com o código corrigido.
> - **Normalização pelo dia e Sim × Não no mesmo dia:** não mudam (0,52 e 0,72).

## Dados e configuração

- **Dados:** 100 sessões de teste, 8 ratos, 56% "Sim"; "lembrou" = D2 > 0 na sessão.
- **Validação:** um rato de fora por vez; a nota da sessão é a média das janelas.
- **Configuração:** fixada antes de rodar; 1000 permutações e 2000 bootstraps por rato.

## Configuração principal (janela de 4 s, normalização por rato, 1–95 Hz)

| Modelo | AUC por sessão | IC 95% (ratos) | AUC média por rato | Ratos > 0,5 | AUC dentro da condição |
|---|---|---|---|---|---|
| R0: só a condição | 0,62 | 0,53–0,73 | 0,62 | 5 de 8 | — |
| **M1: áreas × bandas** | **0,63** | **0,48–0,79** | **0,70** | **6 de 8** | **0,68** |
| M2: M1 + condição | 0,70 | 0,60–0,81 | 0,75 | 7 de 8 | 0,55 |

| Pergunta | Teste | Resultado |
|---|---|---|
| É melhor que o acaso? | Rótulos embaralhados dentro do rato | **p = 0,049**: no limite |
| Vem de ter escolhido a melhor configuração? | Melhor de 8 configurações em cada embaralhamento | **p = 0,083**: não passa |
| Funciona dentro de cada condição? | AUC dentro de 25 / 50 / 75 / NOR | 0,76 / 0,70 / 0,66 / 0,64 |
| Acrescenta algo além da condição/dia? | Rótulos embaralhados dentro de rato × condição | **p = 0,095**: não |
| O pipeline detecta um efeito real quando ele existe? | Controle positivo (+6 dB de teta nas sessões "Sim") | AUC 0,90, peso de teta positivo nas 4 áreas |

**AUC por rato (M1):** R1 0,67 · R2 0,76 · R3 0,30 · R4 0,73 · R5 0,96 · R7 0,38 · R8 1,00 (só 4 sessões) ·
R9 0,83.

**O que o modelo usa:** ver [`pesos_M1.png`](pesos_M1.png). Com sinal igual nas 8 rodadas:
- **beta em DGV mais baixa nas sessões "Sim"** (−0,65);
- **teta em CA3b e em DGD mais alta** (+0,40 e +0,34).

## Sensibilidade

| Variante | M1 AUC | AUC por rato | p (acaso) | p (seleção) | p (além da condição) |
|---|---|---|---|---|---|
| Principal (4 s) | 0,63 | 0,70 | 0,049 | 0,083 | 0,095 |
| Janela de 3 s (= notebook do Pedro) | 0,63 | 0,69 | 0,052 | 0,084 | 0,10 |
| Sem o R8 (exclusão posterior do PDF) | 0,62 | 0,65 | 0,061 | 0,10 | 0,13 |
| Sem o R3 (conferência rápida, sem permutações) | 0,74 | — | — | — | — |

As outras normalizações:
- **por sessão:** 0,41–0,42;
- **nenhuma:** 0,44.

A **normalização por rato** é a única acima do acaso, mas fica no limite e depende muito do R3 (AUC 0,30 nele).

## Teste decisivo: normalização pelo dia (sessões de amostra)

Cada condição foi gravada num dia. Para tirar a "assinatura do dia" (eletrodo, impedância, estado do animal
naquele dia), cada sessão de teste foi normalizada pela média e pelo desvio das **sessões de amostra A1–A4
do mesmo rato × condição**. Essas sessões não têm rótulo, foram gravadas no mesmo dia e têm 3–4 sessões por
dia; são 101 no total.

`uv run python -m modelo.rodar --normalizacao dia` → `2026-12-11_janela4s_normdia/`

| | Norm. por rato | **Norm. pelo dia** |
|---|---|---|
| M1: AUC por sessão (IC 95%) | 0,63 (0,48–0,79) | **0,52 (0,42–0,68)** |
| M1: AUC média por rato | 0,70 | 0,62 (5 de 8 > 0,5) |
| M1: p, rótulos embaralhados dentro do rato | 0,049 | **0,31** |
| M1: AUC dentro da condição | 0,68 | 0,56 |
| M1: correlação com o D2 (Spearman) | 0,14 | −0,03 |
| M2 − R0 | +0,08 | +0,02 |
| Controle positivo (+6 dB de teta) | 0,90 | **0,92** |

- **Com o dia removido, o M1 fica no acaso.** O resultado da norma por rato vinha, em boa parte, da diferença
  **entre os dias de gravação**, e não da memória.
- **O controle positivo continua em 0,92:** a normalização pelo dia não "apaga" um efeito real de teta. Ela
  só apaga o que é do dia.
- **Não usar como evidência o p = 0,043 da permutação dentro de rato × condição:** a nula dela fica em 0,41,
  abaixo do acaso (artefato de embaralhar dentro de grupos pequenos depois dessa normalização). A AUC
  observada de 0,52 é acaso.
- **Ressalva:** a referência do dia tem 3–4 sessões, contra 12–16 por rato, então a normalização é mais
  ruidosa. Um efeito de memória muito menor que +6 dB de teta poderia ficar escondido.

## Tentativa 1 de melhoria: só o início do teste

**Hipótese:** a resposta à novidade é mais forte quando o rato encontra o objeto novo (o SHAP do TCC da
Joyce apontou o início da tentativa). Por isso, só as janelas dos primeiros N segundos (t = 0 = 1º quadro do
vídeo; o LFP já vem cortado nele).

- **Configuração:** normalização pelo dia (com as sessões A inteiras).
- **Variantes:** 60 s e 120 s, fixadas antes de rodar.
- **Comando:** `uv run python -m modelo.rodar --normalizacao dia --ate-s 60`

| Trecho do teste | M1 AUC (IC 95%) | AUC média por rato | p (embaralhado no rato) | Controle positivo |
|---|---|---|---|---|
| Sessão inteira | 0,52 (0,42–0,68) | 0,62 | 0,31 | 0,92 |
| Primeiros 120 s | 0,49 (0,38–0,66) | 0,56 | 0,57 | 0,92 |
| Primeiros 60 s | 0,50 (0,37–0,69) | 0,53 | 0,54 | 0,87 |

- **Resultado:** não ajudou. O M1 fica no acaso nas duas variantes.
- **O controle positivo continua alto:** um efeito de teta desse tamanho seria detectado no início da sessão.
  O efeito não aparece na potência média por área × banda.
- **A norma por rato também cai** (0,63 → 0,57 com 60 s): com menos tempo de sinal, a assinatura do dia
  fica mais fraca. É mais um indício de que esse resultado vinha do dia.

## Tentativa 2 de melhoria: comunicação entre áreas

**Hipótese:** a memória aparece na comunicação entre CA3 e giro denteado, e não na potência de cada área.
Atributos calculados no sinal bruto (`modelo/comunicacao.py`), por janela de 4 s:
- **coerência teta** (4–12 Hz) entre eletrodos, média por par de áreas: 10 atributos;
- **acoplamento teta-gama** (índice de modulação de Tort; gama lento 30–55 Hz e rápido 65–95 Hz) por área:
  8 atributos.

A razão teta/gama não entrou: em dB ela é uma diferença de potências, que a LogReg sobre áreas × bandas já
combina.

- **Configuração fixada:** normalização pelo dia, sessão inteira.
- **Comando:** `uv run python -m modelo.comunicacao && uv run python -m modelo.rodar_comunicacao`

| Modelo | AUC por sessão (IC 95%) | AUC por rato | p (embaralhado no rato) | p (dentro de rato × condição) |
|---|---|---|---|---|
| R0: só a condição | 0,62 (0,53–0,73) | 0,62 | — | — |
| C1: comunicação, norm. pelo dia | 0,38 (0,28–0,47) | 0,40 | 0,92 | 0,90 |
| C2: áreas × bandas + comunicação, norm. pelo dia | 0,44 (0,36–0,54) | 0,48 | 0,72 | 0,32 |
| C2, norm. por rato (só referência) | 0,58 (0,42–0,73) | 0,65 | — | — |

- **Controle positivo** (oscilação teta comum a todos os eletrodos nas sessões "Sim"): **AUC 0,95**. O
  pipeline detecta mudança de coerência quando ela existe.
  - A amplitude é 1,5 × o desvio de teta. Com 0,5, a coerência quase não muda: a teta inverte de fase entre
    camadas, e um seno em fase com todos os eletrodos cancela parte da coerência que já existe.
- **Correção da seleção** (melhor de 4 configurações): p = 0,31.
- **Resultado:** a comunicação entre áreas também não carrega sinal de "lembrou" que generalize para um rato
  novo.
  - AUC abaixo de 0,5 com p alto quer dizer ausência de sinal, e não sinal invertido.
  - Os pesos têm sinal estável entre as rodadas (por exemplo, acoplamento de gama rápido em CA3b +0,24 em
    8/8), mas o padrão dos ratos de treino não vale para o rato de fora.

## Tentativa 3 de melhoria: sem as sessões com problema anotado

**Hipótese:** sessões em que o rato não explorou ou mexeu no objeto (D2 sem significado) ou em que o sinal
estava ruim atrapalham o modelo.

- **Critério fixado antes de rodar** (`modelo/anotacoes.py`, coluna "acontencimento" de
  `dados_sessões_comportamento_acontecimentos.xlsx`):
  - **comportamento:** derrubou, roeu ou trocou o objeto; objeto caiu; não explorou / explorou pouco; falha na
    tentativa; fio preso; dormiu;
  - **sinal:** sinal ruim, desconectou, sinal igual, mudanças no sinal, ruído, "ver signal".
- **Comando:** `uv run python -m modelo.rodar --normalizacao dia --excluir-anotadas comportamento|sinal|ambos`

| Sessões excluídas | Sessões (ratos) | Norm. **pelo dia**: AUC (p) | Norm. por rato (referência): AUC (p) |
|---|---|---|---|
| Nenhuma | 100 (8) | 0,52 (0,31) | 0,63 (0,049) |
| Comportamento (14) | 83 (7; o R8 fica sem "Não") | 0,56 (0,19) | 0,54 (0,33) |
| Sinal (9) | 91 (8) | 0,50 (0,48) | 0,66 (0,024) |
| Ambos (22) | 77 (7) | 0,54 (0,35) | 0,55 (0,31) |

*p* = rótulos embaralhados dentro do rato (1000×). Controle positivo de 0,84 a 0,94 em todas as variantes.

- **Com a normalização pelo dia, continua no acaso** em todas as variantes.
  - O *p* = 0,03 da permutação dentro de rato × condição na variante "comportamento" não vale como evidência:
    com essa normalização, a nula fica abaixo de 0,5 (ver acima).
- **Com a normalização por rato, tirar as sessões de comportamento derruba o 0,63 para 0,54.** Parte do
  resultado vinha dessas sessões: elas são quase todas "Não" e se concentram em certos dias.
- **O *p* = 0,024 de "sinal" com norm. por rato não resiste à correção:** foram 6 variantes olhadas.

## Tentativa 4: janela de 1 s

`uv run python -m modelo.rodar --janela-s 1 --normalizacao dia`

| Janela | Norm. pelo dia: AUC (p) | Norm. por rato: AUC (p) |
|---|---|---|
| 4 s | 0,52 (0,31) | 0,63 (0,049) |
| 3 s | — | 0,63 (0,052) |
| 1 s | 0,525 (0,31) | 0,63 (0,046) |

- **Não muda o resultado.** O M1 tira a média da área × banda na janela, e a nota da sessão é a média das
  janelas; a média das médias é praticamente a média da sessão, qualquer que seja o tamanho da janela.
- **O controle positivo sobe para 0,99, mas não é comparável:** ele insere teta em 1 s de cada janela, o que
  numa janela de 1 s cobre a janela inteira.
- **O tamanho da janela só faz diferença com outro desenho:** atributos que medem a dinâmica dentro da janela
  (variância, rajadas, CNN), ou janelas alinhadas a eventos curtos do comportamento (um episódio de
  exploração dura ~1–3 s).

## Tentativa 5: três testes rápidos

`uv run python -m modelo.testes_rapidos` → `2026-12-11_testes_rapidos/`. Todos com rato de fora e atributos
área × banda (1–95 Hz, 4 s); desenho fixado antes de rodar.

| Teste | Normalização | Métrica | Resultado | Nula | p |
|---|---|---|---|---|---|
| **1. Sim × Não no mesmo dia** (20 dias com os dois) | cada T pelas T do mesmo dia (sem rótulo) | AUC dentro do dia | **0,72** | 0,50 | **0,012** |
| 2. Teste × amostra | cada sessão pelas A + T do mesmo dia | AUC dentro do dia | 0,56 | 0,50 | 0,15 |
| 3. Random Forest | pelo dia (sessões A) | AUC por sessão | 0,49 | 0,50 | 0,63 (200 perm.) |

### O teste 1 resiste às verificações feitas

- **Não é a ordem da tentativa nem o lado do objeto novo.**
  - Esses dois explicam parte do rótulo: sozinhos, dão AUC dentro do dia de 0,62. A T2 é mais "Não", e o
    lado alterna entre as tentativas.
  - Mas a nota do M1 não acompanha a ordem (Spearman 0,05; nota média igual em T1–T4) nem o lado.
  - Tirando o efeito médio da tentativa, a AUC dentro do dia fica em 0,74.
- **Por rato:** R1 0,88 · R2 0,93 · R3 0,44 · R4 0,50 · R5 1,00 · R7 0,60 · R8 1,00 (1 dia) · R9 0,67.
  São 6 de 8 acima de 0,5.
- **Por condição:** 25% 0,69 · 50% 0,85 · 75% 0,56 · NOR 0,82.
- **Pesos estáveis (8/8 rodadas):**
  - beta **mais baixa** em DGV (−0,36), CA3c (−0,25) e CA3b (−0,21);
  - teta **mais alta** em CA3b (+0,23) e DGD (+0,21);
  - gama alto mais alto em CA3b (+0,29).
- **Controle positivo** (+6 dB de teta nas "Sim"): AUC dentro do dia 0,98.

### Ressalvas antes de chamar de "memória"

1. **Lembrou × explorou mais.** Teta alta com beta baixa é a assinatura de **rato em movimento, explorando**.
   Para ter D2 > 0 o rato precisa explorar; sessões com pouca exploração dão D2 ruidoso, muitas vezes ≤ 0.
   O modelo pode estar vendo **quanto o rato explorou**, e não se lembrou. Para separar os dois, é preciso o
   tempo de exploração ou a locomoção de cada sessão (Ana Paula / vídeo).
2. **Muitas análises olhadas.** O p = 0,012 sobrevive à correção pelos 3 testes desta rodada (0,05/3 =
   0,017), mas não a uma correção por tudo o que foi testado na semana. É um achado **exploratório**: precisa
   ser confirmado com o desenho fixo (por exemplo, nos ratos novos ou com outros atributos).
3. **Só 20 dias** têm sessões "Sim" e "Não"; vários ratos entram com 1–2 dias.

## Conclusões

1. **Temos um pipeline funcional e reprodutível:** um comando faz tudo, dos `.mat` à tabela. Ele reproduzia o
   0,685 do Pedro, mas os dois tinham o mesmo erro no tratamento de eletrodos ausentes (ver a correção no topo).
2. **A norma por rato não vê memória:** com o código corrigido dá 0,63, no limite do acaso (p = 0,049), sem
   resistir à correção da seleção (p = 0,083) e muito dependente do R3. E **desaparece quando a assinatura do dia é
   removida** pelas sessões de amostra (0,52, p = 0,31). O modelo reconhecia o dia/condição, e o rótulo varia com
   a condição (NOR tem 80% de "Sim").
3. **O padrão "teta alta em CA3b" também é do dia:** ele distingue dias com mais e menos "Sim", não sessões
   com e sem memória dentro do mesmo dia.
4. **Nenhum atributo de sessão inteira testado carrega sinal de memória:** potência por área × banda, início
   da sessão (60 e 120 s), coerência teta e acoplamento teta-gama, com ou sem as sessões com problema
   anotado. Todos ficam no acaso depois de remover o dia, enquanto os controles positivos ficam entre 0,87 e
   0,95.
5. **Comparando sessões do mesmo dia, aparece um sinal (AUC dentro do dia 0,72, p = 0,012):** teta mais alta
   e beta mais baixa nas sessões "Sim". Ele não é explicado pela ordem da tentativa nem pelo lado do objeto,
   mas pode refletir **quanto o rato explorou**, e não a memória. É exploratório e precisa ser confirmado.
6. **O que sobra é alinhar ao comportamento:** comparar o LFP durante a exploração do objeto novo × do
   familiar, dentro da mesma sessão. Isso depende dos horários de exploração (com a Ana Paula).

## Próximos passos (aprimoramento)

- **Manter a normalização pelo dia como padrão** em qualquer modelo novo: é a única que separa memória de dia.
- **Comparar T com A do mesmo dia diretamente:** a diferença teste − amostra no mesmo dia é o contraste de
  novidade/memória mais limpo que os dados permitem.
- **Olhar o comportamento:** separar os trechos em que o rato explora o objeto novo (vídeo/TTL). O espectro
  médio da sessão inteira dilui um efeito que só existe durante a exploração.
- Usar o D2 contínuo como alvo (regressão), em vez do limiar D2 > 0.
- Testar a CNN de novo com a normalização pelo dia e 1–95 Hz. Ela precisa passar no controle positivo antes.
- Confirmar a origem do mapa de sub-regiões (DGV 1–6, CA3b 7–8, CA3c 9–10, DGD 11–16).
