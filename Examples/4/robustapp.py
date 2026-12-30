import streamlit as st
import numpy as np
import matplotlib.pyplot as plt
plt.style.use('ggplot')

from pyomo.environ import *
opt = SolverFactory("gurobi")
from pyomo.opt import SolverFactory

def robust(Pc,Qcmax,Dmean,Pmean,K,M):

	model = ConcreteModel()

	#model variables: continuous
	model.Qc = Var(domain=NonNegativeReals,bounds=(0,Qcmax)) #contract quantity
	model.P = Var(domain=NonNegativeReals) #market price
	model.D = Var(domain=NonNegativeReals) #demand
	#dual variable
	model.mu = Var(domain=NonNegativeReals) 
	#binary variables
	model.umu = Var(domain=Binary) 

	#definition of the objective function
	def Obj_rule(model):
		return Pc*model.Qc+model.P*(model.D-model.Qc)
	model.Obj = Objective(rule=Obj_rule, sense=minimize)


	#constraints uncertainty budget
	def budget1(model):
		return (model.P-Pmean)**2+(model.D-Dmean)**2 <= K
	model.budget_cons1 = Constraint(rule=budget1)

	def budget2(model):
		return K-(model.P-Pmean)**2-(model.D-Dmean)**2 <= model.umu*M
	model.budget_cons2 = Constraint(rule=budget2)

	def budget3(model):
		return model.mu <= (1-model.umu)*M
	model.budget_cons3 = Constraint(rule=budget3)

	#constraints stationarity
	def stat1(model):
		return -(model.D-model.Qc)+2*model.mu*(model.P-Pmean) == 0
	model.stat_cons1 = Constraint(rule=stat1)

	def stat2(model):
		return -model.P+2*model.mu*(model.D-Dmean) == 0
	model.stat_cons2 = Constraint(rule=stat2)

	result = opt.solve(model)
	
	return model.Obj(), model.Qc(), model.D()-model.Qc(), model.D(), model.P()

# Función para calcular los outputs y graficar
def calculate_and_plot(Pc, Qcmax, Dmean, Pmean, K_values, M):
    # Inicializar listas para almacenar los resultados
    OF_values = []
    Qc_values = []
    Q_values = []
    D_values = []
    P_values = []

    # Iterar sobre los valores de K
    for K in K_values:
        # Llamar a la función robust con el valor actual de K
        OF, Qc, Q, D, P = robust(Pc, Qcmax, Dmean, Pmean, K, M)

        # Almacenar los resultados en las listas
        OF_values.append(OF)
        Qc_values.append(Qc)
        Q_values.append(Q)
        D_values.append(D)
        P_values.append(P)

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 12))

    # Primera figura
    ax1.plot(K_values, OF_values, label='OF')
    ax1.set_xlabel('K')
    ax1.set_ylabel('Valor')
    ax1.set_title('OF evolution as a function of K')
    ax1.legend()
    ax1.grid(True)

    # Segunda figura
    ax2.plot(K_values, Qc_values, label='Qc')
    ax2.plot(K_values, Q_values, label='Q')
    ax2.plot(K_values, D_values, label='D')
    ax2.plot(K_values, P_values, label='P')
    ax2.set_xlabel('K')
    ax2.set_ylabel('Valor')
    ax2.set_title('Output evolution as a function of K')
    ax2.legend()
    ax2.grid(True)

    # Mostrar el gráfico en Streamlit
    st.pyplot(fig)

# Crear la interfaz de la aplicación con Streamlit
def main():
    st.title('Robust model')
    if st.checkbox('Show model formulation'):
            st.subheader("Robust optimization model formulation")
            st.latex(r'''
                \begin{align*}
                &\min_{Q_C} \max_{\widetilde{P},\widetilde{D}} \quad P_CQ_C+\widetilde{P} (\widetilde{D}-Qc)\\
                &\rm{s.t.}\\
                &\quad 0\leq Q_C \leq Q_C^{max}\\
                & \quad \widetilde{P}, \widetilde{D} \in \Omega\\
				& \quad \Omega\equiv (\widetilde{P}-\bar{P})^2+(\widetilde{D}-\bar{D})^2 \leq K
                \end{align*}
            ''')
			
            st.subheader("Equivalent deterministic formulation")
            st.latex(r'''
                \begin{align*}
                &\min_{Q_C,\widetilde{P},\widetilde{D},\mu} \quad P_CQ_C+\widetilde{P} (\widetilde{D}-Qc)\\
                &\rm{s.t.}\\
                &\quad 0\leq Q_C \leq Q_C^{max}\\
				& \quad -\widetilde{D}+Q_C+2\mu(\widetilde{P}-\bar{P})=0\\
                & \quad -\widetilde{P}+2\mu(\widetilde{D}-\bar{D})=0\\ 
                & \quad 0 \leq K-(\widetilde{P}-\bar{P})^2-(\widetilde{D}-\bar{D})^2 \perp \mu \geq 0
				\end{align*}
            ''')
                    
        
    # Parámetros de entrada
    Pc = st.sidebar.slider('Pc', min_value=0, max_value=100, value=45)
    Qcmax = st.sidebar.slider('Qcmax', min_value=0, max_value=100, value=90)
    Dmean = st.sidebar.slider('Dmean', min_value=0, max_value=100, value=100)
    Pmean = st.sidebar.slider('Pmean', min_value=0, max_value=100, value=40)
	# Generar los valores de K
    K_max = st.sidebar.slider('K',min_value=0, max_value=100, value=100)+1
    M = 100000
    K_values=range(0,K_max,20)
	
    # Calcular y mostrar los resultados
    calculate_and_plot(Pc, Qcmax, Dmean, Pmean, K_values, M)

if __name__ == '__main__':
    main()
