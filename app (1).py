import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

# ==============================================================================
# CONFIGURAÇÃO INICIAL DA PÁGINA
# ==============================================================================
st.set_page_config(
    page_title="Sistema de Análise Estatística - Desempenho de Estudantes",
    page_icon="📊",
    layout="wide"
)

DISCIPLINAS = ["math score", "reading score", "writing score"]
NOMES_DISCIPLINAS = {
    "math score": "Matemática",
    "reading score": "Leitura",
    "writing score": "Escrita",
}
NOMES_GRUPOS = {
    "gender": "Gênero",
    "race/ethnicity": "Grupo Étnico",
    "parental level of education": "Escolaridade dos Responsáveis",
    "lunch": "Tipo de Alimentação",
    "test preparation course": "Curso Preparatório",
}


# ==============================================================================
# FUNÇÕES MODULARES (Etapas 3, 4, 5, 6-9 e 10)
# ==============================================================================
@st.cache_data
def carregar_dados(caminho="StudentsPerformance.csv"):
    return pd.read_csv(caminho)


def aplicar_filtros(df):
    st.sidebar.title("Painel de Controle e Filtros")
    st.sidebar.markdown("Combine os cinco filtros abaixo para segmentar os dados:")

    opcoes_genero = sorted(df["gender"].unique().tolist())
    opcoes_raca = sorted(df["race/ethnicity"].unique().tolist())
    ordem_edu = [
        "some high school",
        "high school",
        "some college",
        "associate's degree",
        "bachelor's degree",
        "master's degree",
    ]
    opcoes_edu = [e for e in ordem_edu if e in df["parental level of education"].unique()]
    opcoes_edu += [e for e in sorted(df["parental level of education"].unique()) if e not in opcoes_edu]
    opcoes_almoco = sorted(df["lunch"].unique().tolist())
    opcoes_prep = sorted(df["test preparation course"].unique().tolist())

    sel_genero = st.sidebar.multiselect("1. Gênero", options=opcoes_genero, default=opcoes_genero)
    sel_raca = st.sidebar.multiselect("2. Grupo étnico", options=opcoes_raca, default=opcoes_raca)
    sel_edu = st.sidebar.multiselect("3. Escolaridade dos responsáveis", options=opcoes_edu, default=opcoes_edu)
    sel_almoco = st.sidebar.multiselect("4. Tipo de alimentação", options=opcoes_almoco, default=opcoes_almoco)
    sel_prep = st.sidebar.multiselect("5. Curso preparatório", options=opcoes_prep, default=opcoes_prep)

    df_filtrado = df[
        df["gender"].isin(sel_genero)
        & df["race/ethnicity"].isin(sel_raca)
        & df["parental level of education"].isin(sel_edu)
        & df["lunch"].isin(sel_almoco)
        & df["test preparation course"].isin(sel_prep)
    ].copy()

    return df_filtrado


def calcular_estatisticas(serie):
    """Calcula todas as medidas descritivas solicitadas para uma série numérica."""
    s = serie.dropna()
    if s.empty:
        return None
    modas = s.mode()
    moda_str = ", ".join(f"{m:.0f}" for m in modas.tolist()) if not modas.empty else "N/A"
    q1 = float(np.percentile(s, 25))
    q2 = float(np.percentile(s, 50))
    q3 = float(np.percentile(s, 75))
    return {
        "Média": float(s.mean()),
        "Mediana (Q2)": float(s.median()),
        "Moda": moda_str,
        "Mínimo": float(s.min()),
        "Máximo": float(s.max()),
        "Amplitude": float(s.max() - s.min()),
        "Variância amostral": float(s.var(ddof=1)) if len(s) > 1 else 0.0,
        "Desvio padrão amostral": float(s.std(ddof=1)) if len(s) > 1 else 0.0,
        "1º Quartil (Q1)": q1,
        "2º Quartil (Q2)": q2,
        "3º Quartil (Q3)": q3,
    }


def gerar_conclusoes_dinamicas(df_filtrado):
    """Gera conclusões automaticamente atualizadas com base no DataFrame filtrado."""
    medias = df_filtrado[DISCIPLINAS].mean()
    melhor_disc = medias.idxmax()
    pior_disc = medias.idxmin()

    corr = df_filtrado[DISCIPLINAS].corr()
    pares = [
        ("Matemática", "Leitura", corr.loc["math score", "reading score"]),
        ("Matemática", "Escrita", corr.loc["math score", "writing score"]),
        ("Leitura", "Escrita", corr.loc["reading score", "writing score"]),
    ]
    maior_par = max(pares, key=lambda x: abs(x[2]))

    conclusoes = []

    # Conclusão 1: melhor desempenho médio
    conclusoes.append({
        "titulo": "1. Disciplina com melhor desempenho médio",
        "resultado": (
            f"No recorte atual ({len(df_filtrado)} estudantes), **{NOMES_DISCIPLINAS[melhor_disc]}** "
            f"apresenta a maior média (**{medias[melhor_disc]:.2f}**), enquanto "
            f"**{NOMES_DISCIPLINAS[pior_disc]}** tem a menor média (**{medias[pior_disc]:.2f}**)."
        ),
        "interpretacao": (
            f"A diferença entre a maior e a menor média é de **{medias[melhor_disc] - medias[pior_disc]:.2f} pontos**."
        ),
        "implicacao": (
            f"Ações de reforço podem priorizar **{NOMES_DISCIPLINAS[pior_disc]}**, sem descuidar das demais disciplinas."
        ),
        "limitacao": (
            "A média isolada pode ser influenciada por notas extremas; recomenda-se observar também a mediana e o boxplot."
        ),
    })

    # Conclusão 2: curso preparatório
    grupos_prep = df_filtrado.groupby("test preparation course")[DISCIPLINAS].mean()
    if "completed" in grupos_prep.index and "none" in grupos_prep.index:
        diff_math = grupos_prep.loc["completed", "math score"] - grupos_prep.loc["none", "math score"]
        diff_read = grupos_prep.loc["completed", "reading score"] - grupos_prep.loc["none", "reading score"]
        diff_writ = grupos_prep.loc["completed", "writing score"] - grupos_prep.loc["none", "writing score"]
        n_comp = int((df_filtrado["test preparation course"] == "completed").sum())
        n_none = int((df_filtrado["test preparation course"] == "none").sum())
        conclusoes.append({
            "titulo": "2. Desempenho por participação no curso preparatório",
            "resultado": (
                f"Estudantes que concluíram o curso preparatório (n={n_comp}) diferem daqueles que não concluíram "
                f"(n={n_none}) em **{diff_math:+.2f}** pts (Matemática), **{diff_read:+.2f}** pts (Leitura) e "
                f"**{diff_writ:+.2f}** pts (Escrita)."
            ),
            "interpretacao": (
                "No recorte analisado, observa-se associação positiva entre concluir o curso preparatório e obter médias mais altas."
            ),
            "implicacao": (
                "Ampliar o acesso e o acompanhamento do curso preparatório pode ser uma estratégia pedagógica relevante."
            ),
            "limitacao": (
                "Os dados são observacionais: não é possível afirmar causalidade direta, pois fatores externos (motivação, rotina de estudos) não foram medidos."
            ),
        })
    else:
        conclusoes.append({
            "titulo": "2. Desempenho por participação no curso preparatório",
            "resultado": "O filtro atual não contém simultaneamente estudantes dos grupos 'completed' e 'none'.",
            "interpretacao": "Sem os dois grupos presentes, não é possível calcular a diferença entre médias.",
            "implicacao": "Selecione ambas as categorias de curso preparatório na barra lateral para comparar os grupos.",
            "limitacao": "Comparação indisponível no subconjunto selecionado.",
        })

    # Conclusão 3: correlação
    conclusoes.append({
        "titulo": "3. Disciplinas com maior correlação",
        "resultado": (
            f"O par com maior correlação de Pearson é **{maior_par[0]} × {maior_par[1]}** (**r = {maior_par[2]:.4f}**)."
        ),
        "interpretacao": (
            "Valores positivos próximos de 1 indicam forte associação linear: estudantes com notas mais altas em uma disciplina tendem a ter notas altas na outra."
        ),
        "implicacao": (
            "Práticas pedagógicas integradas entre leitura e escrita tendem a beneficiar ambas as competências simultaneamente."
        ),
        "limitacao": (
            "Correlação não implica causalidade: uma alta correlação reflete associação estatística, não relação de causa e efeito."
        ),
    })

    return conclusoes


# ==============================================================================
# CARREGAMENTO DOS DADOS
# ==============================================================================
try:
    df = carregar_dados("StudentsPerformance.csv")
except FileNotFoundError:
    st.error("Arquivo 'StudentsPerformance.csv' não encontrado na pasta do projeto.")
    st.stop()
except Exception as e:
    st.error(f"Erro ao carregar a base de dados: {e}")
    st.stop()

df_filtrado = aplicar_filtros(df)

# ==============================================================================
# CABEÇALHO E NAVEGAÇÃO (Etapas 2 e 10)
# ==============================================================================
st.title("📊 Sistema Web para Análise Estatística de Estudantes")
st.subheader("Exploração descritiva, visualização gráfica e comparação de desempenho escolar")
st.markdown(
    """
    Este sistema permite analisar a base **Students Performance in Exams** (Kaggle), contendo
    informações demográficas e notas de **Matemática**, **Leitura** e **Escrita** de estudantes.
    """
)
st.divider()

if df_filtrado.empty:
    st.warning(
        "⚠️ Nenhum estudante atende à combinação atual de filtros na barra lateral. "
        "Selecione ao menos uma categoria em cada filtro para visualizar os resultados."
    )
    st.stop()

# Navegação principal com 6 abas (Etapa 10.1)
secao = st.tabs([
    "🏠 Página inicial",
    "🔎 Exploração dos dados",
    "📐 Estatística descritiva",
    "📈 Visualização gráfica",
    "👥 Comparação de grupos",
    "📝 Conclusões",
])

# ------------------------------------------------------------------------------
# 1. PÁGINA INICIAL
# ------------------------------------------------------------------------------
with secao[0]:
    st.header("Página Inicial")
    st.info(
        "💡 Utilize os **5 filtros interativos** na barra lateral para segmentar os estudantes. "
        "Todos os indicadores, gráficos, comparações e conclusões são atualizados automaticamente."
    )

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Estudantes na base", f"{len(df)}")
    c2.metric("Estudantes filtrados", f"{len(df_filtrado)}")
    c3.metric("Variáveis (colunas)", f"{df.shape[1]}")
    c4.metric("Valores ausentes", f"{int(df.isnull().sum().sum())}")

    with st.expander("ℹ️ Sobre a base de dados (Students Performance in Exams)", expanded=True):
        st.markdown(
            """
            - **Variáveis qualitativas nominais:** `gender`, `race/ethnicity`, `lunch`, `test preparation course`.
            - **Variável qualitativa ordinal:** `parental level of education`.
            - **Variáveis quantitativas discretas (0 a 100):** `math score`, `reading score`, `writing score`.
            - **Qualidade dos dados:** base limpa, sem valores ausentes e sem registros duplicados.
            """
        )

    if st.button("Verificar status do recorte atual"):
        st.success(f"Sistema pronto! {len(df_filtrado)} de {len(df)} registros ativos nos filtros.")

# ------------------------------------------------------------------------------
# 2. EXPLORAÇÃO DOS DADOS (Etapa 3)
# ------------------------------------------------------------------------------
with secao[1]:
    st.header("Exploração dos Dados")
    col_e1, col_e2, col_e3, col_e4 = st.columns(4)
    col_e1.metric("Linhas (base original)", df.shape[0])
    col_e2.metric("Linhas (filtradas)", df_filtrado.shape[0])
    col_e3.metric("Colunas", df.shape[1])
    col_e4.metric("Duplicados", int(df.duplicated().sum()))

    st.subheader("Visualização dos registros")
    qtd_linhas = st.slider("Quantidade de registros para visualizar", min_value=5, max_value=50, value=10)
    mostrar_todos = st.checkbox("Mostrar tabela filtrada completa")

    if mostrar_todos:
        st.dataframe(df_filtrado, use_container_width=True)
    else:
        st.dataframe(df_filtrado.head(qtd_linhas), use_container_width=True)

    st.subheader("Estrutura da base (variáveis, tipos e valores ausentes)")
    resumo_colunas = pd.DataFrame({
        "Variável": df.columns,
        "Tipo de dado": df.dtypes.astype(str).values,
        "Valores ausentes": df.isnull().sum().values,
        "Valores únicos (base original)": [df[c].nunique() for c in df.columns],
    })
    st.dataframe(resumo_colunas, use_container_width=True, hide_index=True)

    st.download_button(
        label="⬇️ Exportar dados filtrados (CSV)",
        data=df_filtrado.to_csv(index=False).encode("utf-8"),
        file_name="students_performance_filtrado.csv",
        mime="text/csv",
    )

# ------------------------------------------------------------------------------
# 3. ESTATÍSTICA DESCRITIVA (Etapa 5)
# ------------------------------------------------------------------------------
with secao[2]:
    st.header("Estatística Descritiva")
    disc_sel = st.selectbox(
        "Selecione uma disciplina",
        options=DISCIPLINAS,
        format_func=lambda x: NOMES_DISCIPLINAS[x],
    )

    stats_sel = calcular_estatisticas(df_filtrado[disc_sel])
    if stats_sel is not None:
        m1, m2, m3, m4, m5 = st.columns(5)
        m1.metric("Média", f"{stats_sel['Média']:.2f}")
        m2.metric("Mediana", f"{stats_sel['Mediana (Q2)']:.2f}")
        m3.metric("Desvio padrão", f"{stats_sel['Desvio padrão amostral']:.2f}")
        m4.metric("Mínimo", f"{stats_sel['Mínimo']:.2f}")
        m5.metric("Máximo", f"{stats_sel['Máximo']:.2f}")

    st.subheader("Comparação completa entre as três disciplinas")
    tabela_stats = {}
    for d in DISCIPLINAS:
        res = calcular_estatisticas(df_filtrado[d])
        tabela_stats[NOMES_DISCIPLINAS[d]] = {
            k: (f"{v:.2f}" if isinstance(v, float) else str(v))
            for k, v in res.items()
        }
    st.dataframe(pd.DataFrame(tabela_stats), use_container_width=True)

# ------------------------------------------------------------------------------
# 4. VISUALIZAÇÃO GRÁFICA (Etapas 6, 7 e 8)
# ------------------------------------------------------------------------------
with secao[3]:
    st.header("Visualização Gráfica")

    tipo_viz = st.radio(
        "Escolha a visualização:",
        ["Médias por disciplina (Barras)", "Histograma", "Boxplot", "Dispersão e Correlação"],
        horizontal=True,
    )

    if tipo_viz == "Médias por disciplina (Barras)":
        medias = df_filtrado[DISCIPLINAS].mean()
        labels = [NOMES_DISCIPLINAS[d] for d in DISCIPLINAS]
        fig, ax = plt.subplots(figsize=(7, 4))
        barras = ax.bar(labels, medias.values, color=["#4C72B0", "#55A868", "#DD8452"], edgecolor="black")
        ax.set_title("Média das notas por disciplina")
        ax.set_ylabel("Nota média")
        ax.set_ylim(0, 100)
        for b in barras:
            ax.text(
                b.get_x() + b.get_width() / 2,
                b.get_height() + 1.5,
                f"{b.get_height():.2f}",
                ha="center",
                va="bottom",
                fontsize=9,
            )
        st.pyplot(fig)
        plt.close(fig)

    elif tipo_viz == "Histograma":
        disc_hist = st.selectbox(
            "Disciplina para o histograma",
            options=DISCIPLINAS,
            format_func=lambda x: NOMES_DISCIPLINAS[x],
            key="disc_hist",
        )
        bins = st.slider("Quantidade de intervalos (bins)", min_value=5, max_value=40, value=15)
        fig, ax = plt.subplots(figsize=(7, 4))
        ax.hist(df_filtrado[disc_hist], bins=bins, color="#4C72B0", edgecolor="black")
        ax.set_title(f"Distribuição das notas de {NOMES_DISCIPLINAS[disc_hist]}")
        ax.set_xlabel("Nota")
        ax.set_ylabel("Frequência")
        st.pyplot(fig)
        plt.close(fig)

    elif tipo_viz == "Boxplot":
        modo_box = st.radio("Modo de exibição:", ["Comparar as 3 disciplinas", "Disciplina individual"], horizontal=True)
        fig, ax = plt.subplots(figsize=(7, 4))
        if modo_box == "Comparar as 3 disciplinas":
            dados_box = [df_filtrado[d].dropna() for d in DISCIPLINAS]
            ax.boxplot(
                dados_box,
                labels=[NOMES_DISCIPLINAS[d] for d in DISCIPLINAS],
                patch_artist=True,
                boxprops=dict(facecolor="#55A868"),
            )
            ax.set_title("Boxplot comparativo das três disciplinas")
        else:
            disc_box = st.selectbox(
                "Disciplina para o boxplot",
                options=DISCIPLINAS,
                format_func=lambda x: NOMES_DISCIPLINAS[x],
                key="disc_box",
            )
            ax.boxplot(
                df_filtrado[disc_box].dropna(),
                labels=[NOMES_DISCIPLINAS[disc_box]],
                patch_artist=True,
                boxprops=dict(facecolor="#55A868"),
            )
            ax.set_title(f"Boxplot de {NOMES_DISCIPLINAS[disc_box]}")
        ax.set_ylabel("Nota")
        st.pyplot(fig)
        plt.close(fig)

    else:
        st.subheader("Gráfico de dispersão entre duas disciplinas")
        col_x, col_y = st.columns(2)
        eixo_x = col_x.selectbox(
            "Disciplina no eixo X",
            options=DISCIPLINAS,
            index=0,
            format_func=lambda x: NOMES_DISCIPLINAS[x],
        )
        eixo_y = col_y.selectbox(
            "Disciplina no eixo Y",
            options=DISCIPLINAS,
            index=1,
            format_func=lambda x: NOMES_DISCIPLINAS[x],
        )

        if len(df_filtrado) < 2:
            st.warning("São necessários pelo menos 2 registros para exibir dispersão e correlação.")
        else:
            fig, ax = plt.subplots(figsize=(7, 4))
            ax.scatter(df_filtrado[eixo_x], df_filtrado[eixo_y], alpha=0.6, color="#4C72B0")
            ax.set_xlabel(NOMES_DISCIPLINAS[eixo_x])
            ax.set_ylabel(NOMES_DISCIPLINAS[eixo_y])
            ax.set_title(f"Dispersão: {NOMES_DISCIPLINAS[eixo_x]} × {NOMES_DISCIPLINAS[eixo_y]}")
            st.pyplot(fig)
            plt.close(fig)

            st.subheader("Matriz e Mapa de Correlação (Pearson)")
            correlacao = df_filtrado[DISCIPLINAS].corr()
            corr_exib = correlacao.copy()
            corr_exib.index = [NOMES_DISCIPLINAS[d] for d in DISCIPLINAS]
            corr_exib.columns = [NOMES_DISCIPLINAS[d] for d in DISCIPLINAS]
            st.dataframe(corr_exib.round(4), use_container_width=True)

            fig_c, ax_c = plt.subplots(figsize=(6, 4.5))
            im = ax_c.imshow(correlacao.values, cmap="coolwarm", vmin=-1, vmax=1)
            fig_c.colorbar(im, ax=ax_c, fraction=0.046, pad=0.04)
            nomes_eixos = [NOMES_DISCIPLINAS[d] for d in DISCIPLINAS]
            ax_c.set_xticks(range(len(nomes_eixos)))
            ax_c.set_yticks(range(len(nomes_eixos)))
            ax_c.set_xticklabels(nomes_eixos)
            ax_c.set_yticklabels(nomes_eixos)
            for i in range(len(nomes_eixos)):
                for j in range(len(nomes_eixos)):
                    ax_c.text(
                        j, i, f"{correlacao.values[i, j]:.3f}",
                        ha="center", va="center", color="black", fontsize=10,
                    )
            ax_c.set_title("Mapa de Correlação entre as Disciplinas")
            plt.tight_layout()
            st.pyplot(fig_c)
            plt.close(fig_c)

# ------------------------------------------------------------------------------
# 5. COMPARAÇÃO DE GRUPOS (Etapa 9)
# ------------------------------------------------------------------------------
with secao[4]:
    st.header("Comparação entre Grupos")
    var_grupo = st.selectbox(
        "Selecione a variável de agrupamento",
        options=list(NOMES_GRUPOS.keys()),
        index=4,  # padrão: test preparation course
        format_func=lambda x: NOMES_GRUPOS[x],
    )

    comparacao = df_filtrado.groupby(var_grupo)[DISCIPLINAS].mean().round(2)
    contagem_grupo = df_filtrado.groupby(var_grupo).size().rename("Quantidade (n)")
    tabela_comp = pd.concat([contagem_grupo, comparacao], axis=1)
    tabela_comp.columns = ["Quantidade (n)"] + [NOMES_DISCIPLINAS[d] for d in DISCIPLINAS]

    st.subheader(f"Médias e tamanho dos grupos por {NOMES_GRUPOS[var_grupo]}")
    st.dataframe(tabela_comp, use_container_width=True)

    # Gráfico de barras agrupadas
    fig_g, ax_g = plt.subplots(figsize=(8, 4.5))
    x = np.arange(len(comparacao.index))
    largura = 0.25
    for idx, d in enumerate(DISCIPLINAS):
        ax_g.bar(x + (idx - 1) * largura, comparacao[d].values, largura, label=NOMES_DISCIPLINAS[d])
    ax_g.set_xticks(x)
    ax_g.set_xticklabels(comparacao.index.astype(str), rotation=20, ha="right")
    ax_g.set_ylabel("Nota média")
    ax_g.set_ylim(0, 100)
    ax_g.set_title(f"Média das disciplinas por {NOMES_GRUPOS[var_grupo]}")
    ax_g.legend()
    plt.tight_layout()
    st.pyplot(fig_g)
    plt.close(fig_g)

# ------------------------------------------------------------------------------
# 6. CONCLUSÕES (Etapa 11)
# ------------------------------------------------------------------------------
with secao[5]:
    st.header("Conclusões da Análise")
    st.info("As conclusões abaixo são recalculadas dinamicamente de acordo com os filtros ativos.")
    for item in gerar_conclusoes_dinamicas(df_filtrado):
        st.subheader(item["titulo"])
        st.markdown(f"- **Resultado observado:** {item['resultado']}")
        st.markdown(f"- **Interpretação:** {item['interpretacao']}")
        st.markdown(f"- **Implicação prática:** {item['implicacao']}")
        st.markdown(f"- **Limitação:** {item['limitacao']}")
