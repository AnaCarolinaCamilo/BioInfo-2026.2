# Resultados: lembrou × não lembrou (08/12/2026)

## Dados e configuração

- **Dados:** 100 sessões de teste, 8 ratos, 56% "Sim"; "lembrou" = D2 > 0 na sessão.
- **Validação:** um rato de fora por vez; a nota da sessão é a média das janelas.
- **Configuração:** fixada antes de rodar; 1000 permutações e 2000 bootstraps por rato.

## Configuração principal (janela de 4 s, normalização por rato, 1–95 Hz)

| Modelo | AUC por sessão | IC 95% (ratos) | AUC média por rato | Ratos > 0,5 | AUC dentro da condição |
|---|---|---|---|---|---|
| R0: só a condição | 0,62 | 0,53–0,73 | 0,62 | 5 de 8 | — |
| **M1: áreas × bandas** | **0,70** | **0,60–0,79** | **0,75** | **6 de 8** | **0,69** |
| M2: M1 + condição | 0,71 | 0,62–0,80 | 0,76 | 8 de 8 | 0,59 |

| Pergunta | Teste | Resultado |
|---|---|---|
| É melhor que o acaso? | Rótulos embaralhados dentro do rato | **p = 0,003** |
| O 0,70 vem de ter escolhido a melhor configuração? | Melhor de 6 configurações em cada embaralhamento | **p = 0,006**: não |
| Funciona dentro de cada condição? | AUC dentro de 25 / 50 / 75 / NOR | 0,70 / 0,71 / 0,61 / 0,72 |
| Acrescenta algo além da condição/dia? | Rótulos embaralhados dentro de rato × condição | **p = 0,06**: limítrofe, não significativo |
| O pipeline detecta um efeito real quando ele existe? | Controle positivo (+6 dB de teta nas sessões "Sim") | AUC 0,92, peso de teta positivo nas 4 áreas |

**AUC por rato (M1):** R1 0,79 · R2 0,78 · R3 0,50 · R4 0,68 · R5 0,91 · R7 0,50 · R8 1,00 (só 4 sessões) ·
R9 0,83.

**O que o modelo usa:** os pesos têm o mesmo sinal nas 8 rodadas (ver [`pesos_M1.png`](pesos_M1.png)).
- **Teta em CA3b é mais alta nas sessões "Sim"** (+0,80, 8/8 rodadas).
- **Teta e beta em DGV são mais baixas** (−0,48 e −0,44, 8/8).
- Na prática, é um contraste de teta entre CA3b e DGV.

## Sensibilidade

| Variante | M1 AUC | AUC por rato | p (acaso) | p (seleção) | p (além da condição) |
|---|---|---|---|---|---|
| Principal (4 s) | 0,70 | 0,75 | 0,003 | 0,006 | 0,06 |
| Janela de 3 s (= notebook do Pedro) | 0,685 | 0,74 | 0,004 | 0,008 | 0,08 |
| Sem o R8 (exclusão posterior do PDF) | 0,67 | 0,69 | 0,006 | 0,008 | 0,12 |

As outras normalizações confirmam o que o Pedro viu:
- **por sessão:** 0,41–0,42;
- **nenhuma:** 0,47.

Só a **normalização por rato** funciona.

## Conclusões

1. **Temos um modelo funcional e reprodutível:** um comando faz tudo, dos `.mat` à tabela. O 0,685 do Pedro
   se reproduz exatamente.
2. **O sinal é real:** fica acima do acaso e sobrevive à correção da seleção em todas as variantes.
3. **Ainda não dá para dizer que é memória e não o dia da gravação.** Cada condição foi gravada num dia.
   Embaralhando os rótulos só dentro de rato × condição, a AUC nula já fica em 0,59, e o M1 passa dela com
   p entre 0,06 e 0,12. O M2 também não supera a condição nesse teste (p = 0,15).
4. **O modelo é transdutivo:** a normalização usa as sessões (sem rótulo) do rato novo, então ele precisa de
   várias sessões do rato para prever.

## Próximos passos (aprimoramento)

- **Normalizar cada sessão de teste pelas sessões de amostra (A) do mesmo dia:** tira a assinatura do dia
  sem apagar o rótulo. É o teste direto do ponto 3.
- Usar o D2 contínuo como alvo (regressão), em vez do limiar D2 > 0.
- Testar a CNN de novo só com a mesma normalização por rato e 1–95 Hz. Ela precisa passar no controle
  positivo antes.
- Confirmar a origem do mapa de sub-regiões (DGV 1–6, CA3b 7–8, CA3c 9–10, DGD 11–16).
