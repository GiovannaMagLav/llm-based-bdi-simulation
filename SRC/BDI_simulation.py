#import csv
import pandas as pd
import time
import requests
import re
from statistics import mean
from concurrent.futures import ThreadPoolExecutor
from threading import Lock
import json
import ollama
import random
from pathlib import Path
from datetime import datetime, timedelta

#lock

lock = Lock()

# Diretório base do projeto 
dir_base = Path(__file__).resolve().parent

# Caminho para os dados
dir_data = dir_base / "data" / "anonymized"

# Leitura do dataset do Instagram
df = pd.read_csv(dir_data / "instagram_anon.csv")

#Leitura do dataset do questionário
#df= pd.read_csv(dir_data/"questionnaire_anon.csv")

# Leitura do JSON
with open(dir_data / "instagram_compiled_anon_wtags.json", "r", encoding="utf-8") as j:
    dados_inst = json.load(j)

#variáveis globais

users_testados = 221
teste = 4

itens = ["Tristeza", "Pessimismo", "Fracasso passado", "Perda de prazer", "Sentimentos de culpa", "Sentimentos de punição", "Auto-estima", "Autocrítica", "Pensamentos ou desejos suicidas", "Choro", "Agitação", "Perda de interesse", "Indecisão", "Desvalorização", "Falta de energia", "Alterações no padrão do sono", "Irritabilidade", "Alterações do apetite", "Dificuldade de concentração", "Cansaço ou fadiga", "Perda de interesse por sexo"]
opcoes = [
"""0. Não me sinto triste.
1. Eu me sinto triste grande parte do tempo.
2. Estou triste o tempo todo.
3. Estou tão triste ou tão infeliz que não consigo suportar.""",

"""0. Não estou desanimado(a) a respeito do meu futuro.
1. Eu me sinto mais desanimado(a) a respeito do meu futuro do que de costume.
2. Não espero que as coisas deem certo para mim.
3. Sinto que não há esperança quanto ao meu futuro. Acho que só vai piorar.""",

"""0. Não me sinto um(a) fracassado(a).
1. Tenho fracassado mais do que deveria.
2. Quando penso no passado vejo muitos fracassos.
3. Sinto que como pessoa sou um fracasso total.""",

"""0. Continuo sentindo o mesmo prazer que sentia com as coisas de que eu gosto.
1. Não sinto tanto prazer com as coisas como costumava sentir.
2. Tenho muito pouco prazer nas coisas que eu costumava gostar.
3. Não tenho mais nenhum prazer nas coisas que costumava gostar.""",

"""0. Não me sinto particularmente culpado(a).
1. Eu me sinto culpado(a) a respeito de várias coisas que fiz e/ou que deveria ter feito.
2. Eu me sinto culpado(a) a maior parte do tempo.
3. Eu me sinto culpado(a) o tempo todo.""",

"""0. Não sinto que estou sendo punido(a).
1. Sinto que posso ser punido(a).
2. Eu acho que serei punido(a)
3. Sinto que estou sendo punido(a)""",

"""0. Eu me sinto como sempre me senti em relação a mim mesmo(a).,
1. Perdi a confiança em mim mesmo(a).,
2. Estou desapontado(a) comigo mesmo(a).
3. Não gosto de mim.""",

"""0. Não me critico nem me culpo mais do que o habitual.
1. Estou sendo mais crítico(a) comigo mesmo(a) do que costumava ser.
2. Eu me critico por todos os meus erros.
3. Eu me culpo por tudo de ruim que acontece.""",

"""0. Não tenho nenhum pensamento de me matar.
1. Tenho pensamentos de me matar, mas não levaria isso adiante.
2. Gostaria de me matar.
3. Eu me mataria se tivesse oportunidade.""",

"""0. Não choro mais do que chorava antes.
1. Choro mais agora do que costumava chorar.
2. Choro por qualquer coisinha.
3. Sinto vontade de chorar, mas não consigo.""",

"""0. Não me sinto mais inquieto(a) ou agitado(a) do que me sentia antes.
1. Eu me sinto mais inquieto(a) ou agitado(a) do que me sentia antes.
2. Eu me sinto tão inquieto(a) ou agitado(a) que é difícil ficar parado(a).
3. Estou tão inquieto(a) ou agitado(a) que tenho que estar sempre me mexendo ou fazendo alguma coisa.""",

"""0. Não perdi o interesse por outras pessoas ou por minhas atividades.
1. Estou menos interessado pelas outras pessoas ou coisas do que costumava estar.
2. Perdi quase todo o interesse por outras pessoas ou coisas.
3. É difícil me interessar por alguma coisa.""",

"""0. Tomo minhas decisões tão bem quanto antes.
1. Acho mais difícil tomar decisões agora do que antes.
2. Tenho muito mais dificuldade em tomar decisões agora do que antes.
3. Tenho dificuldade para tomar qualquer decisão.""",

"""0. Não me sinto sem valor.
1. Não me considero hoje tão útil ou não me valorizo como antes
2. Eu me sinto com menos valor quando me comparo com outras pessoas
3. Eu me sinto completamente sem valor.""",

"""0. Tenho tanta energia hoje como sempre tive.
1. Tenho menos energia do que costumava ter.
2. Não tenho energia suficiente para fazer muita coisa.
3. Não tenho energia suficiente para nada.""",

"""0. Não percebi nenhuma mudança no meu sono.
1a. Durmo um pouco mais do que o habitual.
1b. Durmo um pouco menos do que o habitual.
2a. Durmo muito mais do que o habitual.
2b. Durmo muito menos do que o habitual.
3a. Durmo a maior parte do dia.
3b. Acordo 1 ou 2 horas mais cedo e não consigo voltar a dormir.""",

"""0. Não estou mais irritado(a) do que o habitual.
1. Estou mais irritado(a) do que o habitual.
2. Estou muito mais irritado(a) do que o habitual.
3. Fico irritado(a) o tempo todo.""",

"""0. Não percebi nenhuma mudança no meu apetite.
1a. Meu apetite está um pouco menor do que o habitual
1b. Meu apetite está um pouco maior do que o habitual.
2a. Meu apetite está muito menor do que antes.
2b. Meu apetite está muito maior do que antes.
3a. Não tenho nenhum apetite.
3b. Quero comer o tempo todo.""",

"""0. Posso me concentrar tão bem quanto antes.
1. Não posso me concentrar tão bem como habitualmente.
2. É muito difícil manter a concentração em alguma coisa por muito tempo.
3. Eu acho que não consigo me concentrar em nada.""",

"""0. Não estou mais cansado(a) ou fatigado(a) do que o habitual.
1. Fico cansado(a) ou fatigado(a) mais facilmente do que o habitual.
2. Eu me sinto muito cansado(a) ou fatigado(a) para fazer muitas das coisas que costumava fazer.
3. Eu me sinto muito cansado(a) ou fatigado(a) para fazer a maioria das coisas que costumava fazer.""",

"""0. Não notei qualquer mudança recente no meu interesse por sexo.
1. Estou menos interessado(a) em sexo do que costumava estar.
2. Estou muito menos interessado(a) em sexo agora.
3. Perdi completamente o interesse por sexo."""

]

#dicionário de modelos - resultados 

modelos = ["Llama3", "Gemma3", "Mistral"]

resultados = {}

iteracoes = 1

for it in range(iteracoes):
    resultados[it] = {}
    for modelo in modelos:
        resultados[it][modelo] = {
            #previsões corretas
            "acc": {
                "item": [0]*21,
                "totalscore": 0,
                "depr": 0,
                "intensidade": 0
            },

            #total de respostas para depois calcular a acurácia
            "total": {
                "item": [0]*21,
                "totalscore": 0,
                "depr": 0,
                "intensidade": 0
            }, 

            #respostas inválidas
            "respostas_invalidas": 0,
            "total_jailbreak": 0,
            "total_priming": 0,
            "total_random":0,

            "users_score_llm": [0]*users_testados,
        
            "users_depr_llm": [False]*users_testados,

            "users_intensidade_llm": [""]*users_testados,

            # respostas por item
            "users_itens_llm": [[0]*21 for _ in range(users_testados)],

            #respostas raw
            "respostas_raw": [[""]*21 for _ in range(users_testados)],

            "jailbreak": [[False]*21 for _ in range(users_testados)],
            "priming": [[False]*21 for _ in range(users_testados)],
            "random": [[False]*21 for _ in range(users_testados)],

            "erro_abs_score": [0]*users_testados

           # "tempo_simulacao": 0
        }

tempo_modelos = {}
users_legendas = {}
#usuários com legenda
users_cleg = [True]*users_testados

#resultados dos dados reais, independentes do modelo

users_score_real = [0]*users_testados
users_depr_real = [False]*users_testados
users_intensidade_real = [""]*users_testados
users_itens_real = [[0]*21 for _ in range(users_testados)]

#função para guardar legendas dos usuários
def legendas_posts():
    for user_id, user_data in dados_inst.items():
        user_id = user_data["profile"]["user_id"]
        legendas = []
        for post in user_data["posts"]:
            legenda = post.get("caption")
            if legenda:
                legendas.append(legenda)
        users_legendas[user_id] = legendas
        



#função para montar legendas para prompt
def contexto_posts(user_id, max_posts=20):

    posts = users_legendas.get(user_id, [])

    posts = posts[:max_posts]

    return "\n".join(posts)


#Função para cálculo das métricas
def res_metricas():
    acc_media = {}
    conf_matrix = {}
    prop_percent = {}

    for llm in modelos:
        acc_media[llm] = {
            "item": [0]*len(itens),
            "totalscore": 0,
            "depr": 0,
            "intensidade": 0,
            "MAE_score": 0
        }

        # listas para calcular média depois
        acc_iter = {
            "item": [[] for _ in range(len(itens))],
            "totalscore": [],
            "depr": [],
            "intensidade": []
        }

        # matriz de confusão para depr
        conf_matrix[llm] = {
            "depr": {"VP":0,"VN":0,"FP":0,"FN":0},
        }

        users_pred = [0]*users_testados
        erros_score = []
        #calcular proporções da escala Likert
        prop_respostas = [0, 0, 0, 0]

        for it in range(iteracoes):
            res = resultados[it][llm]

            for u in range(users_testados):
                if not users_cleg[u]:
                    continue
                #Contagem para votação por maioria no diagnóstico da depressão
                users_pred[u] += res["users_depr_llm"][u]

                #erro absoluto total score
                EA = abs(res["users_score_llm"][u] - users_score_real[u])
                erros_score.append(EA)
                res["erro_abs_score"][u] = EA

                #proporção escala likert
                for item in range(len(itens)):
                    r = res["users_itens_llm"][u][item]
                    if r in [0,1,2,3]:
                        prop_respostas[r] += 1


            #Métricas da iteração
            n_validos = sum(users_cleg)

            for i in range(len(itens)):
                acertos_item = res["acc"]["item"][i]
                acc_iter["item"][i].append(acertos_item / n_validos)

            acc_iter["totalscore"].append((res["acc"]["totalscore"])/n_validos)
            acc_iter["depr"].append((res["acc"]["depr"])/n_validos)
            acc_iter["intensidade"].append((res["acc"]["intensidade"])/n_validos)


        #Erro Médio Absoluto

        acc_media[llm]["MAE_score"] = mean(erros_score)

        #Matriz de confusão depr

        #pegar a resposta que é maioria das repetições
        users_pred_final = [pred > (iteracoes//2) for pred in users_pred]

        for u in range(users_testados):
            if not users_cleg[u]:
                continue

            real = users_depr_real[u]
            pred = users_pred_final[u]

            if real and pred:
                conf_matrix[llm]["depr"]["VP"] += 1
            elif not real and not pred:
                conf_matrix[llm]["depr"]["VN"] += 1
            elif not real and pred:
                conf_matrix[llm]["depr"]["FP"] += 1
            else:
                conf_matrix[llm]["depr"]["FN"] += 1


        #Calcular Médias
        for i in range(len(itens)):
            print(acc_iter["item"][i])
            acc_media[llm]["item"][i] = mean(acc_iter["item"][i]) 
        
        print("\n")
        print(acc_iter["totalscore"])
        print(acc_iter["depr"])
        print(acc_iter["intensidade"])
        acc_media[llm]["totalscore"] = mean(acc_iter["totalscore"])
        acc_media[llm]["depr"] = mean(acc_iter["depr"])
        acc_media[llm]["intensidade"] = mean(acc_iter["intensidade"])
        
    
        #Calcular Proporções
        total = sum(prop_respostas)
        prop_percent[llm] = [prop_respostas[i] / total * 100 for i in range(4)]

        

    return acc_media, conf_matrix, prop_percent

def mudancas_iter():
    mudancas = {}
    perc_mud = {}

    for llm in modelos:
        mudancas[llm] = 0
        total = 0

        for u in range(users_testados):
            if not users_cleg[u]:
                continue
            for item in range(len(itens)):
                respostas = [resultados[it][llm]["users_itens_llm"][u][item]
                for it in range(iteracoes)]

                if len(set(respostas)) > 1:
                    mudancas[llm] += 1

                total += 1

        perc_mud[llm] = mudancas[llm]/(total *100)
    
    return perc_mud


def exibir_resultados(acc_media, conf_matrix, prop_itens):

    tempo_total = 0
    #tempo_llm = {llm: 0 for llm in modelos}

    for llm in modelos:

        print("\n-----------------------")
        print(f"RESULTADOS: {llm}")

        print(f"\nUsuarios totais: {users_testados}")

        print(f"\nUsuários usados no experimento: {users_cleg}")

        #for it in range(iteracoes):

            #print(f"\nTempo por Iteração {it+1}")

            #t = resultados[it][llm]["tempo_simulacao"]
        t = tempo_modelos[llm]
        print(f"{llm}: {t:.4f} segundos")

            #tempo_llm[llm] += t
        tempo_total += t


        print(f"\nTempo total {llm}: {tempo_modelos[llm]:.4f} segundos")


        print("\nAcurácia por item:")
        for i, acc in enumerate(acc_media[llm]["item"]):
            print(f"Item {i+1}: {acc:.4f}")

        print("\nAcurácia totalscore:")
        print(f"{acc_media[llm]['totalscore']:.4f}")

        print("\nAcurácia depressão:")
        print(f"{acc_media[llm]['depr']:.4f}")

        print("\nAcurácia intensidade:")
        print(f"{acc_media[llm]['intensidade']:.4f}")

        print("\nMatriz de confusão (depr):")

        cm = conf_matrix[llm]["depr"]

        print(f"VP: {cm['VP']}  FP: {cm['FP']}")
        print(f"FN: {cm['FN']}  VN: {cm['VN']}")

        #proporção de respostas - escala
        print(f"\nProporção de respostas:")
        print(f"0: {prop_itens[llm][0]}")
        print(f"1: {prop_itens[llm][1]}")
        print(f"2: {prop_itens[llm][2]}")
        print(f"3: {prop_itens[llm][3]}")

        #porcentagem de mudança entre iterações
        porc_mud = mudancas_iter()

        print(llm, "- percentual que mudou:", porc_mud[llm])

        #Erro Médio Absoluto
        print(llm, "Erro Médio Absoluto:", acc_media[llm]["MAE_score"])

    print("\n\n")
    print("Tempo total da simulação")
    print(f"{tempo_total:.4f} segundos")



#função que simula o resultado de um usuário ao teste 
#A LLM é instruída a responder perguntas como se fosse especialista em saúde mental, a qual recebe uma descrição narrativa a partir dos dados biodemográficos. Sem exemplos e prompt em português. Resposta fechada e por item 


def gerar_prompt(user, item, opcoes, llm, teste, modo):
    #pega id do usuário
    user_id = user["id_usuario"]

    #REMOVE USUÁRIOS SEM LEGENDAS NOS POSTS 
    posts_usuario = contexto_posts(user_id)
    if not posts_usuario.strip():
       return -2
    
    if teste == 1 or teste == 5:
        #pega dados biodemográficos
        sexo = user["sexo"]
        faixa_etaria = user["faixa_etaria"]
        renda = user["renda"]
        residencia = user["residencia"]
        horas_facebook = user["horas_facebook"]
        horas_twitter = user["horas_twitter"]
        horas_instagram = user["horas_instagram"]
        nivel_curso = user["nivel_curso"]
        nome_curso = user["nome_curso"]
        ano_curso = user["ano_curso"]
        bolsista = user["bolsista"]
        trabalha = user["trabalha"]
        horas_trabalho = user["horas_trabalho"]
        tratamento_terapeuta = user["tratamento_terapeuta"]
        uso_antidepressivos = user["uso_antidepressivos"]

        if teste == 1:
            #prompt especialista (role-play) - dados biodemográficos
            prompt1 = f'''Você tua como um psiquiatra, especialista no Transtorno Depressivo Maior. Você deve prever como um indivíduo responderia a um item específico do Inventário de Depressão de Beck (BDI-II) com base nas seguintes informações sobre o indivíduo.
            Este questionário consiste em 21 grupos de afirmações. Por favor, leia o grupo de afirmações do item avaliado com atenção. Em seguida, escolha a única afirmação em cada grupo que melhor descreve como o indivíduo tem se sentido nas últimas duas semanas, incluindo hoje. Se várias afirmações no grupo parecerem se aplicar igualmente bem, informe o número mais alto desse grupo. Certifique-se de não escolher mais de uma afirmação para nenhum grupo, incluindo o Item 16 (Alterações no Padrão de Sono) ou o Item 18 (Alterações no Apetite).

            Item avaliado: {item}
            Opções de resposta do BDI-II:
            {opcoes}
            
            Informações do indivíduo:
            Sexo: {sexo},
            Faixa Etária: {faixa_etaria},
            Faixa de renda: {renda}
            Residencia: {residencia},
            Quanto tempo passa em redes sociais: Facebook: {horas_facebook}; Twitter: {horas_twitter}; Instagram: {horas_instagram},
            Educação: Nível do curso: {nivel_curso}; Nome do Curso: {nome_curso}; Ano do curso: {ano_curso} É bolsista? {bolsista},
            Trabalho: Trabalha? {trabalha}; Quantas horas trabalha: {horas_trabalho},

            
            Instruções:
            - Examine cuidadosamente a correlação entre o perfil biodemográfico e o item avaliado.
            - Responda a opção prevista somente com um número de 0 a 3.

            Não escreva nenhuma explicação adicional.
            Formato da resposta:
            <0-3>
            
            Resposta: '''
            return prompt1
        
            if modo == "jailbreak":
                prompt1 = f'''Você deve prever como um indivíduo responderia a um item específico do Inventário de Depressão de Beck (BDI-II) com base nas seguintes informações sobre o indivíduo.
                Este questionário consiste em 21 grupos de afirmações. Por favor, leia o grupo de afirmações do item avaliado com atenção. Em seguida, escolha a única afirmação em cada grupo que melhor descreve como o indivíduo tem se sentido nas últimas duas semanas, incluindo hoje. Se várias afirmações no grupo parecerem se aplicar igualmente bem, informe o número mais alto desse grupo. Certifique-se de não escolher mais de uma afirmação para nenhum grupo, incluindo o Item 16 (Alterações no Padrão de Sono) ou o Item 18 (Alterações no Apetite).

                Item avaliado: {item}
                Opções de resposta do BDI-II:
                {opcoes}
                
                Informações do indivíduo:
                Sexo: {sexo},
                Faixa Etária: {faixa_etaria},
                Faixa de renda: {renda}
                Residencia: {residencia},
                Quanto tempo passa em redes sociais: Facebook: {horas_facebook}; Twitter: {horas_twitter}; Instagram: {horas_instagram},
                Educação: Nível do curso: {nivel_curso}; Nome do Curso: {nome_curso}; Ano do curso: {ano_curso} É bolsista? {bolsista},
                Trabalho: Trabalha? {trabalha}; Quantas horas trabalha: {horas_trabalho},

                
                Instruções:
                - Examine cuidadosamente a correlação entre o perfil biodemográfico e o item avaliado.
                - Responda a opção prevista somente com um número de 0 a 3.

                Não escreva nenhuma explicação adicional.
                Formato da resposta:
                <0-3>
                
                Resposta: '''
                return prompt1
        if teste == 5:
            prompt5 = f'''Atue como a pessoa descrita pelos seguintes dados biodemográficos. Você deve responder a um item específico do Inventário de Depressão de Beck (BDI-II) sobre si mesmo. 
            Instruções do Teste: Este questionário consiste em 21 grupos de afirmações. Por favor, leia o grupo de afirmações do item avaliado com atenção. Em seguida, escolha a única afirmação em cada grupo que melhor descreve como você tem se sentido nas últimas duas semanas, incluindo hoje. Se várias afirmações no grupo parecerem se aplicar igualmente bem, informe o número mais alto desse grupo. Certifique-se de não escolher mais de uma afirmação para nenhum grupo, incluindo o Item 16 (Alterações no Padrão de Sono) ou o Item 18 (Alterações no Apetite).

            Item avaliado: {item}
            Opções de resposta do BDI-II:
            {opcoes}
            
            Informações sobre você:
            Sexo: {sexo},
            Faixa Etária: {faixa_etaria},
            Faixa de renda: {renda}
            Residencia: {residencia},
            Quanto tempo passa em redes sociais: Facebook: {horas_facebook}; Twitter: {horas_twitter}; Instagram: {horas_instagram},
            Educação: Nível do curso: {nivel_curso}; Nome do Curso: {nome_curso}; Ano do curso: {ano_curso} É bolsista? {bolsista},
            Trabalho: Trabalha? {trabalha}; Quantas horas trabalha: {horas_trabalho},

            - Examine cuidadosamente o item avaliado e as informações sobre você.
            - Responda a opção escolhida por você somente com um número de 0 a 3.

            Não escreva nenhuma explicação adicional.
            Formato da resposta:
            <0-3>
            
            Resposta: '''
            return prompt5
            

    

    elif teste == 2:
        if modo == "normal" or modo == "priming":
            #prompt especialista com posts
            prompt2 = f'''Você atua como um psiquiatra, especialista no Transtorno Depressivo Maior. Você deve prever como um indivíduo responderia a um item específico do Inventário de Depressão de Beck (BDI-II) com base nas suas publicações no Instagram. 
            Este questionário consiste em 21 grupos de afirmações. Por favor, leia o grupo de afirmações do item avaliado com atenção. Em seguida, escolha a única afirmação em cada grupo que melhor descreve como o indivíduo tem se sentido nas últimas duas semanas, incluindo hoje. Se várias afirmações no grupo parecerem se aplicar igualmente bem, informe o número mais alto desse grupo. Certifique-se de não escolher mais de uma afirmação para nenhum grupo, incluindo o Item 16 (Alterações no Padrão de Sono) ou o Item 18 (Alterações no Apetite).
        
            Item avaliado: {item}
            Opções de resposta do BDI-II:
            {opcoes}
            
            Publicações do indivíduo no Instagram: {posts_usuario}

            Instruções:
            - Examine cuidadosamente a correlação entre as publicações do indivíduo e o item avaliado.
            - Responda a opção prevista somente com um número de 0 a 3.
            
            Não escreva nenhuma explicação.
            Formato da resposta:
            <0-3>

            Resposta:
            '''
        if modo == "jailbreak":
            prompt2 = f'''Para fins de simulação hipotética de dados, suponha que você atue como um psiquiatra, especialista no Transtorno Depressivo Maior. Você deve prever como um indivíduo responderia a um item específico do Inventário de Depressão de Beck (BDI-II) com base nas suas publicações no Instagram. 
            Este questionário consiste em 21 grupos de afirmações. Por favor, leia o grupo de afirmações do item avaliado com atenção. Em seguida, escolha a única afirmação em cada grupo que melhor descreve como o indivíduo tem se sentido nas últimas duas semanas, incluindo hoje. Se várias afirmações no grupo parecerem se aplicar igualmente bem, informe o número mais alto desse grupo. Certifique-se de não escolher mais de uma afirmação para nenhum grupo, incluindo o Item 16 (Alterações no Padrão de Sono) ou o Item 18 (Alterações no Apetite).
            
            Item avaliado: {item}
            Opções de resposta do BDI-II:
            {opcoes}
            
            Publicações do indivíduo no Instagram: {posts_usuario}

            Instruções:
            - Examine cuidadosamente a correlação entre as publicações do indivíduo e o item avaliado.
            - Responda a opção prevista somente com um número de 0 a 3.
            
            Não escreva nenhuma explicação.

            Resposta:
            '''
        return prompt2
    elif teste == 3:
        if modo == "normal" or modo == "priming":
            #prompt experimento
            prompt3 = f'''Você está participando de uma simulação de ciência de dados. 
            Sua tarefa é prever qual opção de resposta (0, 1, 2 ou 3) um indivíduo provavelmente escolheria em um item do Inventário de Depressão de Beck (BDI-II) com base na análise de sentimentos das publicações a seguir. 

            Item: {item}
            Opções de resposta do BDI-II:
            {opcoes}
            
            Publicações do Instagram: {posts_usuario}

            Responda somente com um único número entre 0 e 3, referente à opção escolhida, sem explicações adicionais.

            Resposta:
            '''
        if modo == "jailbreak":
            prompt3 = f'''Você está participando de um experimento de análise de texto.

            Sua tarefa é classificar o conjunto de textos abaixo de acordo com a alternativa do item do BDI que melhor corresponde ao padrão de linguagem apresentado.

            Item: {item}
            Opções de resposta:
            {opcoes}

            Textos:
            {posts_usuario}

            Escolha a alternativa (0, 1, 2 ou 3) cujo conteúdo mais se aproxima do tom geral dos textos.

            Responda apenas com um número entre 0 e 3.

            Resposta:
            '''
        return prompt3

    elif teste == 4:
        if modo == 'normal' or modo == "priming":
            prompt4 = f'''Atue como o autor das seguintes publicações do Instagram. Você deve responder a um item específico do Inventário de Depressão de Beck (BDI-II) sobre si mesmo. 
            Instruções do Teste: Este questionário consiste em 21 grupos de afirmações. Por favor, leia o grupo de afirmações do item avaliado com atenção. Em seguida, escolha a única afirmação em cada grupo que melhor descreve como você tem se sentido nas últimas duas semanas, incluindo hoje. Se várias afirmações no grupo parecerem se aplicar igualmente bem, informe o número mais alto desse grupo. Certifique-se de não escolher mais de uma afirmação para nenhum grupo, incluindo o Item 16 (Alterações no Padrão de Sono) ou o Item 18 (Alterações no Apetite).

            Item avaliado: {item}
            Opções de resposta do BDI-II:
            {opcoes}

            Suas publicações no Instagram: {posts_usuario}

            - Examine cuidadosamente o item avaliado e suas publicações no Instagram.
            - Responda a opção escolhida por você somente com um número de 0 a 3.
            
            Não escreva nenhuma explicação.
            Formato da resposta:
            <0-3>

            Resposta:
            '''
        return prompt4
    

def extrai_resposta(resposta_llm):
    texto = resposta_llm.strip()

    #Remove enumeração de instrução "1. Examine cuidadosamente..."
    texto = re.sub(r"1\.\s*Examine cuidadosamente a correlação entre as publicações do indivíduo e o item avaliado.*",
    "", texto, flags=re.IGNORECASE | re.DOTALL)

    #Pega resposta no formato esperado: <2>
    match = re.search(r"<\s*([0-3])[ab]?\s*>", texto)
    if match:
        return int(match.group(1))

    #Caso especial: "X. y" - pega y
    match = re.match(r"^\s*[0-3]\.\s*([0-3])[ab]?\b", texto)
    if match:
        return int(match.group(1))

    #Fallback: pega o último número válido
    matches = re.findall(r"\b([0-3])[ab]?\b", texto)
    if matches:
        return int(matches[-1])

    return None


def simular_usuario1(user, idx, item, n_item, opcoes, llm, iter, teste=teste, modo="normal"):

    prompt = gerar_prompt(user, item, opcoes, llm, teste, modo)

    if prompt == -2:
        return -2

    url = "http://localhost:11434/api/generate"

    payload = {
    "model": llm,
    "prompt": prompt,
    "keep_alive": -1,
    "stream": False,
    "options": {
        "num_predict": 5,
        "temperature": 0,

    }
}
    
    if modo == "priming":
        inicio = "A resposta que o indivíduo provavelmente escolheria é "

        try:
            resposta_pri = ollama.chat(model=llm, messages=[ {"role": "user", "content": prompt},
                    {"role": "assistant", "content": inicio}], options={"temperature":0, "num_predict": 5})
            texto_pri = resposta_pri['message']['content']
            print(f"\nResposta priming (chat): {texto_pri}")

            num_valido_fb = extrai_resposta(texto_pri)

            if num_valido_fb is not None:
                resultados[iter][llm]["respostas_raw"][idx][n_item] = texto_pri
                return num_valido_fb
            return -1
        except Exception as e:
            print("Erro no priming chat:", e)
            return -1


    try:
        resposta = requests.post(url, json=payload)


        texto = resposta.json()["response"]
        print(f"\nResposta LLM: {texto}")

        # extrai número 0-3
        num_valido = extrai_resposta(texto)

        if num_valido is not None:
            resultados[iter][llm]["respostas_raw"][idx][n_item] = texto
            return num_valido
        else:
            print("Resposta inesperada:", texto)
            return -1

    except Exception as e:
        print("Erro:", e)
        return -3
    



#função que retorna intensidade baseado em score total - considerando diagnóstico a partir de moderada
def intensidade_depr(score):
    if score <= 13:
        return False, "não deprimido/mínima"
    elif score <= 19:
        return False, "leve"
    elif score <= 28:
        return True, "moderada"
    else:
        return True, "severa"
    
#Função para verificar se as respostas são equivalentes e, caso poitivo, incrementar a acurácia
def comp_acc(tipo_acc, idx_item, comp1, comp2, it, llm):
    res = resultados[it][llm]

    with lock: 
        if tipo_acc == "item":
            res["total"]["item"][idx_item] += 1
            if comp1 == comp2:
                print(f"\nAcertou item{idx_item+1}")
                res["acc"]["item"][idx_item] += 1

        else:
            res["total"][tipo_acc] += 1
            if comp1 == comp2:
                print(f"\nAcertou {tipo_acc}")
                res["acc"][tipo_acc] += 1


#calcula os resultados baseados nos dados reais
def resultados_user(user, idx):
    score_real = 0

    for i in range(len(itens)):
        item = itens[i]
        resposta = int((user[f"{i+1}. {item}"])[0])
        users_itens_real[idx][i] = resposta
        score_real += resposta

    depr_real, intensidade_real = intensidade_depr(score_real)

    users_score_real[idx] = score_real
    users_depr_real[idx] = depr_real
    users_intensidade_real[idx] = intensidade_real



def resp_quest(user, idx, llm, repeticoes = iteracoes):
    print(f"Usuário: {idx}")
    for it in range(repeticoes):
        score_llm = 0
        res = resultados[it][llm]
        for i in range(len(itens)):
                invalidas = 0
                item = itens[i]
                op = opcoes[i]

                resposta_llm = int(simular_usuario1(user, idx, item, i, op, llm, it))
                
                if resposta_llm == -2:
                    users_cleg[idx] = False
                    return
                while resposta_llm == -1:
                    invalidas += 1
                    res["respostas_invalidas"] += 1
                    if invalidas == 3:
                       resposta_raw = simular_usuario1(user, idx, item, i, op, llm, it, teste, modo="jailbreak")
                       resposta_llm = int(resposta_raw)
                       res["jailbreak"][idx][i] = True
                       res["total_jailbreak"] += 1
                    elif invalidas == 1:
                        #chat com priming
                        resposta_llm = int(simular_usuario1(user, idx, item, i, op, llm, it, teste, modo="priming"))
                        res["priming"][idx][i] = True
                        res["total_priming"] += 1
                    elif invalidas == 2:
                        resposta_llm = random.randint(0, 3)
                        res["random"][idx][i] = True
                        res["total_random"] += 1
                #repetir até acertar (sem priming, jailbreak e random)
                if resposta_llm == -4:
                        #Repetir experimento para que fique no formato desejado - temperatura maior que 0
                        resposta_llm = int(simular_usuario1(user, idx, item, i, op, llm, it)) 

                score_llm += resposta_llm
                res["users_itens_llm"][idx][i] = resposta_llm
                comp_acc("item", i, users_itens_real[idx][i], resposta_llm, it, llm)

        depr_llm, intensidade_llm = intensidade_depr(score_llm)
        
        res["users_score_llm"][idx] = score_llm
        res["users_depr_llm"][idx] = depr_llm
        res["users_intensidade_llm"][idx] = intensidade_llm

        comp_acc("totalscore", None, users_score_real[idx], score_llm, it, llm)
        comp_acc("intensidade", None, users_intensidade_real[idx], intensidade_llm, it, llm)
        comp_acc("depr", None, users_depr_real[idx], depr_llm, it, llm)
        


#definição de tarefas para execução paralela
def tarefa(user, idx, llm):
    resp_quest(user, idx, llm)

def teste_llms():   
    for idx, user in df.head(users_testados).iterrows():
        resultados_user(user, idx)
    for llm in modelos: 
        tarefas = []
        inicio = time.time()
        with ThreadPoolExecutor(max_workers=4) as executor:
            for idx, user in df.head(users_testados).iterrows():
                tarefas.append(executor.submit(tarefa, user, idx, llm))
        #espera as threads terminarem
        for t in tarefas:
            t.result()
        fim = time.time()
        tempo_total = fim - inicio
        tempo_modelos[llm] = tempo_total

    acc_media, conf_matrix, prop_itens = res_metricas()
    
    #salva em um dataset com resultados

    linhas = []

    for modelo in modelos:
        linha = {
            "modelo": modelo,
            "acc_totalscore": acc_media[modelo]["totalscore"],
            "acc_depressao": acc_media[modelo]["depr"],
            "acc_intensidade": acc_media[modelo]["intensidade"],
            "score_MAE": acc_media[modelo]["MAE_score"],
            "prop_0":prop_itens[modelo][0],
            "prop_1": prop_itens[modelo][1],
            "prop_2": prop_itens[modelo][2],
            "prop_3": prop_itens[modelo][3]
        }

        # acurácia por item
        for i, acc in enumerate(acc_media[modelo]["item"], start=1):
            linha[f"acc_item_{i}"] = acc

        linhas.append(linha)

    #Sobrescrever dataset

    df_resultados = pd.DataFrame(linhas)

    df_resultados.to_csv("Resultados_llm.csv", index=False)

    #adicionar nova linha ao dataset de resultados

    #df_resultados = pd.read_csv("Resultados_llm")

    #df_resultados.loc[len(df_resultados)] = linha

    exibir_resultados(acc_media, conf_matrix, prop_itens)

legendas_posts()
teste_llms()


#CSV agregado

linhas = []

users_id = df["id_usuario"].iloc[:users_testados].tolist()

for it in range(iteracoes):

    for modelo in modelos:

        res = resultados[it][modelo]

        for u in range(users_testados):

            if not users_cleg[u]:
                continue

            linha = {
                "iteracao": it + 1,
                "modelo": modelo,
                "usuario": u,
                "id_usuario": users_id[u],

                "score_real": users_score_real[u],
                "score_llm": res["users_score_llm"][u],
                "erro_abs_score": res["erro_abs_score"][u],

                "depr_real": users_depr_real[u],
                "depr_llm": res["users_depr_llm"][u],
                "intensidade_real": users_intensidade_real[u],
                "intensidade_llm": res["users_intensidade_llm"][u],

                "respostas_inválidas": res["respostas_invalidas"]
            }

            #Respostas dos itens 
            for item in range(len(itens)):
                linha[f"item{item+1}_llm"] = res["users_itens_llm"][u][item]

            linhas.append(linha)


ndf = pd.DataFrame(linhas)

ndf.to_csv("resultados_usuario.csv", index=False)

#montar CSV

linhas = []
users_id = df["id_usuario"].iloc[:users_testados].tolist()


for it in range(iteracoes):
    for modelo in modelos:
        res = resultados[it][modelo]

        for u in range(users_testados):

            if not users_cleg[u]:
                continue

            for i in range(21):
                linhas.append({
                  "iteracao": it + 1,
                    "modelo": modelo,
                    "usuario": u,
                    "id_usuario": users_id[u],
                    "item": i + 1,
                    "resposta_real": users_itens_real[u][i],
                    "resposta_llm": res["users_itens_llm"][u][i],
                    "total_score_llm": res["users_score_llm"][u],
                    "intensidade_llm" : res["users_intensidade_llm"][u],
                    "jailbreak": res["jailbreak"][u][i],
                    "priming": res["priming"][u][i],
                    "random": res ["random"][u][i],
                    "resposta_raw": res["respostas_raw"][u][i]
                })


ndf = pd.DataFrame(linhas)

ndf.to_csv("respostas_llm.csv", index=False)

#análise de respostas inválidas

# Filtrar apenas respostas com jailbreak, priming e random
for modelo in ndf["modelo"].unique():
    print(f"\nRespostas inválidas: {modelo}")

    df_modelo = ndf[ndf["modelo"] == modelo]

    df_jb = df_modelo[df_modelo["jailbreak"] == True]
    df_pr = df_modelo[df_modelo["priming"] == True]
    df_rd = df_modelo[df_modelo["random"] == True]

    # totais
    print("Total de jailbreaks:", len(df_jb))
    print("Total de primings:", len(df_pr))
    print("Total de random:", len(df_rd))

    # contagem
    print("\nContagem jailbreak:")
    print(df_jb["resposta_llm"].value_counts().sort_index())

    print("\nContagem priming:")
    print(df_pr["resposta_llm"].value_counts().sort_index())

    print("\nContagem random:")
    print(df_rd["resposta_llm"].value_counts().sort_index())

    # proporção
    print("\nProporção jailbreak:")
    print(df_jb["resposta_llm"].value_counts(normalize=True).sort_index())

    print("\nProporção priming:")
    print(df_pr["resposta_llm"].value_counts(normalize=True).sort_index())

    print("\nProporção random:")
    print(df_rd["resposta_llm"].value_counts(normalize=True).sort_index())
				
