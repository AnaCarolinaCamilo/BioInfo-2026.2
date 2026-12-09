# Testes do BrainBERT: dá para melhorar o 1 s?

Na varredura de janelas, o BrainBERT congelado com janelas de 1 s deu AUC 0,657 (p = 0,02, 50 permutações). Estes testes tentam melhorar esse resultado e verificar se ele se sustenta. O alvo é lembrou/não lembrou, com validação deixando um rato de fora e 102 sessões.

**Antes de rodar:** os scripts usam os embeddings em cache em `dados_sparq_mat/`. Rode primeiro [`../vit_representacoes.ipynb`](../vit_representacoes.ipynb) e [`../confirma_brainbert_1s.ipynb`](../confirma_brainbert_1s.ipynb). O segundo gera o cache `embeddings_brainbert_1s_180jan.pkl`, com todas as janelas de 1 s de cada sessão. As tabelas de resultado são gravadas em `saida_varredura_janelas/`.

```powershell
python notebooks/02_representacoes/testes_brainbert/04_grade_aninhada.py
```

**Régua sem sinal:** só a condição e o trial dão AUC **0,665**.

## Resultados

| teste | o que faz | resultado |
|---|---|---|
| [`confirma_brainbert_1s.ipynb`](../confirma_brainbert_1s.ipynb) | 1 s com mais sinal por sessão, janelas vizinhas (0,5 e 1,5 s), 1000 permutações | **não confirmado**: 1,5 s 0,570 (p = 0,20), 0,5 s 0,564 (p = 0,18), 1 s com ~3 min de sinal 0,559 (p = 0,27) |
| `01_metades_exploratorio.py` | separa 1ª metade, 2ª metade e último terço da sessão, em janelas de 0,5 a 20 s | a 2ª metade sai acima da 1ª nos 7 tamanhos de janela; o melhor é 1 s na 2ª metade, com 0,640 |
| `02_metades_permutacao.py` | 1000 permutações para a 2ª metade | só 1 s na 2ª metade tem p < 0,05 (0,635, p = 0,03); nas vizinhas e nos outros tamanhos, p ≥ 0,12 |
| `03_condicao_mais_brainbert.py` | condição + BrainBERT contra só a condição; o nulo embaralha os embeddings dentro de cada rato | ganho de +0,00 a +0,04, sempre dentro do nulo (p de 0,08 a 0,57) |
| `04_grade_aninhada.py` | 1280 estratégias: trecho (inteira, 2º+3º terços, 2ª metade, último terço) × janela × atributos × normalização por rato × classificador × com/sem condição | máximo da grade: 0,722 sem a condição e 0,743 com ela. **Com seleção aninhada**, que escolhe a estratégia sem olhar o rato de teste: **0,495** sem a condição e **0,637** com ela |
| `05_cabeca_atencao.py` | camada treinável (atenção sobre as janelas) sobre os embeddings congelados, com permutação | **interrompido** após 2 das 6 variantes (gravação inteira): **0,359** sem a condição e **0,662** com ela, ou seja, nada acima da régua. Não foram rodadas as variantes com 2º+3º terços e 2ª metade, nem a permutação |

## Conclusão

Os embeddings congelados do BrainBERT não preveem "lembrou" de forma robusta nestes dados, nem sozinhos nem somados à condição. Os 0,72–0,74 da grade são o máximo de 1280 tentativas. Quando a escolha da estratégia é feita sem ver o rato de teste, eles caem para o nível do acaso, ou para abaixo da régua da condição. Não use esses máximos como resultado.
