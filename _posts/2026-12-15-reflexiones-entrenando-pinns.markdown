---
layout: post
title: "Algunas reflexiones y experimentando con PINNs"
date: 2026-12-15 14:30:00 -0400
categories: swe dev machine learning
---

# Introducción

Ya que me dijeron que últimamente ando muy troll y perdiendo tiempo en LinkedIn, voy a hacer un post un poco más reflexivo y técnico. En particular, quiero compartir algunas opiniones sobre la mejora continua y el aprendizaje autodidacta, además de mostrar cómo voy estudiando y experimentando con algunos tópicos de interés. En este caso, las *Physics-Informed Neural Networks* (PINNs).

# Algunas aclaraciones

No quiero sonar como el típico gurú, pero mi día a día actualmente, en general, comienza temprano y termina temprano. Para que se hagan una idea de cómo organizo mi rutina:

* Me despierto a las 3:50 AM y desayuno.
* Entreno hasta aproximadamente las 5:40 (entrenamiento de fuerza y luego un poco de caminata inclinada).
* Me toca ir a la oficina dos días a la semana. Cuando trabajo remoto, salgo a caminar más o menos una hora; cuando voy a la oficina, me voy caminando y me toma unos 40 minutos. El lector entenderá que trato de aumentar mi NEAT mediante los pasos diarios, generalmente entre 15k y 20k.
* El resto del día trabajo. Investigo sobre temas que luego aplico para encontrar soluciones a problemas dentro de mi trabajo. Itero con Claude para llegar a soluciones, subo PRs, reviso PRs, escribo *design docs*, etc.
* Cuando llego a casa, estoy tomando un par de cursos sobre arte digital, dibujo en papel y estoy aprendiendo japonés, ya que quiero ir a Japón en algún momento. Cuando viajo a algún lugar, trato de aprender el idioma, así le recuerdo a ciertas zonas del cerebro: ¡hey, existes, despierta!. De esta manera, también ejercito la memoria a corto y largo plazo. Generalmente dedico unos 30 minutos diarios a las cosas que quiero aprender.
* Me voy a dormir tipo 8-9 PM, ya que el descanso también es parte del entrenamiento.

Ahora, ¿me quiero levantar todos los días a entrenar a las 4 AM? No. Hay días en que realmente no quiero ir, pero lo hago igual porque ya es un hábito. Cuando termino, me siento bien.

**Una aclaración:** tengo un contexto familiar que puede no resonar contigo (por ejemplo, no tengo hijos), y mi estilo de vida no es algo que pretenda recomendar o que todos deban copiar. Depende de cómo quiere vivir la vida cada persona. Yo la vivo como quiero vivirla, y soy intransigente en ese sentido, no acepto consejos XD.

# Mi estilo de juego en el mundo tech y profesional

En general, mi percepción es que en el mundo tech hay una suerte de "meta-juego" donde todos siguen una tendencia. Los roles se transforman cada 5 minutos (SWE, ML Engineer, Data Engineer, AI Engineer, XYZ Engineer...). El patrón común, todo sigue un conjunto de meta-reglas y meta-recetas que muchos siguen sin rechistar. Estamos quienes somos más escépticos y "jugamos" de manera no convencional, siendo "mal vistos" en un principio, por no seguir las recetas: "Pero es que la metodología CRISP dice", "pero es que la arquitectura Medallion", "pero es que necesitamos datos y un MLFlow y el data science"... yo escucho "yabadah yiperih washigu". Sin embargo, cuando sales con una solución impresionante todos te preguntan cómo lo hiciste. Yo tengo un meta-juego y un estilo poco convencional, que no digo que haya que imitarse, pero sí opino que hay algunos estándares que están mal pensados y que en ciertos contextos no aplican.

# Practicando e intentando entender las PINNs

Como anécdota, durante la universidad fui ayudante de varias asignaturas (electromagnetismo, introducción a la programación, teoría de circuitos, cálculo numérico, teoría de computación, etc.).

Siempre recuerdo cuando aprendía a resolver PVIs (problemas de valores iniciales) mediante cálculo numérico, en particular utilizando el método de Runge-Kutta. Lo terminé utilizando muchas veces en otros cursos, como Sistemas Lineales Dinámicos y Control Automático, entre otros (mención honoraria a Convertidores Estáticos Multinivel).

Así que pensé: ¿por qué no tomar uno de esos divertidos problemas de cálculo numérico y plantear el siguiente experimento?

* Resolver el PVI con Runge-Kutta.
* Resolverlo mediante una PINN.
* Comparar la PINN con una ANN convencional.

El problema es el siguiente:

Considere un ecosistema simple consistente de conejos con una cantidad más que suficiente de alimento y zorros que depredan los conejos para su alimentación. Un modelo clásico debido a Volterra describe este ecosistema mediante el siguiente par de ecuaciones no lineales de primer orden:

$$
\begin{cases}
\displaystyle \frac{dc}{dt} = 2c - \alpha c z & \quad c(0) = c_0, \cr
\rule{0pt}{2.4em} \displaystyle \frac{dz}{dt} = -z + \alpha c z & \quad z(0) = z_0,
\end{cases}
$$

donde $t$ es el tiempo medido en años, $c = c(t)$ es el número de conejos y $z = z(t)$ el número de zorros, ambos en el instante $t$, y $\alpha$ es una constante positiva que mide la probabilidad de interacción entre miembros de las dos especies.

**2.1** Cuando $\alpha = 0$, conejos y zorros no interactúan. Resuelva la ecuación diferencial a lo largo de un año en el caso en que inicialmente hay 100 animales de cada especie. Compruebe que en tal caso los conejos hacen lo que mejor saben hacer, mientras los zorros se van muriendo de hambre.

**2.2** Calcule la evolución de ambas poblaciones a lo largo de 12 años en el caso en que la constante de interacción es $\alpha = 0.01$ y que la población inicial es de 300 conejos y 150 zorros. ¿Qué conclusión puede extraer en este caso?

**2.3** Repita la simulación anterior, pero con poblaciones iniciales de 15 conejos y 22 zorros. ¿Cuál es ahora la conclusión?

# Jugando con animalitos... ¿y redes neuronales?

El problema plantea tres ejecuciones. Primero, con $\alpha = 0$ y 100 animales de cada especie durante un año. Luego, con $\alpha = 0.01$ durante doce años, partiendo de 300 conejos y 150 zorros. Finalmente, se repite el mismo escenario con 15 conejos y 22 zorros como condiciones iniciales.

Resolví cada caso de dos maneras: primero, implementando manualmente un integrador Runge-Kutta de cuarto orden, y luego utilizando una red neuronal informada por la física (*Physics-Informed Neural Network*, PINN), que no recibe ningún resultado del solver como dato de entrenamiento.

Antes de revisar los gráficos, conviene tener presentes dos propiedades del sistema. Para $\alpha > 0$, ambas derivadas se anulan en:

$$
c^{\ast} = \frac{1}{\alpha} = 100, \qquad z^{\ast} = \frac{2}{\alpha} = 200,
$$

Además, la siguiente cantidad:

$$
H(c, z) = \alpha c - \ln c + \alpha z - 2 \ln z
$$

permanece constante a lo largo de cualquier trayectoria. Basta con derivarla para comprobar que sus términos se cancelan. Por lo tanto, cada órbita es una curva cerrada alrededor de $(100, 200)$, y $H$ sirve también como una medida gratuita de precisión para cualquier método numérico.

## Enfoque 1: ecuaciones de estado y RK4

Agrupar ambas poblaciones en un vector de estado $\mathbf{y} = [c, z]^\top$ permite expresar el problema como un problema de valor inicial estándar: $\mathbf{y}' = \mathbf{f}(t, \mathbf{y})$, $\mathbf{y}(0) = \mathbf{y}_0$.

El lado derecho se implementa en unas pocas líneas:

```python
def rhs(t, y, alpha):
    c, z = y
    return np.array([2 * c - alpha * c * z,
                     -z + alpha * c * z])
```

Por su parte, el paso clásico de RK4 combina cuatro evaluaciones de la pendiente por paso:

```python
def rk4_step(f, t, y, h):
    k1 = f(t, y)
    k2 = f(t + h / 2, y + h / 2 * k1)
    k3 = f(t + h / 2, y + h / 2 * k2)
    k4 = f(t + h, y + h * k3)
    return y + h / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
```

Utilicé un paso fijo de $h = 10^{-3}$ años, equivalente a unas nueve horas de tiempo simulado. Comparado con la solución analítica del escenario 2.1, el mayor error relativo es de $2.7 \times 10^{-13}$. Durante los doce años de simulación, la cantidad conservada $H$ presenta una desviación de $8 \times 10^{-13}$ en el escenario 2.2 y de $5 \times 10^{-11}$ en el escenario 2.3.

El integrador alcanza una precisión cercana a la del límite de máquina para este problema, por lo que lo utilizaré como referencia para todo lo que sigue. Resolver doce años toma apenas 0.17 segundos utilizando NumPy.

## Enfoque 2: una red neuronal informada por la física

Una PINN reemplaza la integración paso a paso por una función aproximadora. Una pequeña red recibe $t$ y devuelve $(c, z)$. Mediante diferenciación automática se obtienen $dc/dt$ y $dz/dt$, y la función de pérdida mide cuánto se desvían esas derivadas de las ecuaciones diferenciales en una grilla de puntos de colocación (*collocation points*).

El entrenamiento no utiliza datos: solamente las ecuaciones y las condiciones iniciales.

Una implementación naïve de esta idea tiene dificultades con este problema. Para resolverlas, tomé cuatro decisiones:

**Variables logarítmicas.** En el escenario 2.3, la población de conejos pasa de 656 a 0.94, una variación de casi tres órdenes de magnitud. Ajustar esos valores directamente con una red tanh resulta bastante complicado. En su lugar, la red predice $u = \ln(c/c_0)$ y $v = \ln(z/z_0)$. Al dividir cada ecuación por su respectiva población, obtenemos:

$$
\frac{du}{dt} = 2 - \alpha z_0 e^{v}, \qquad \frac{dv}{dt} = -1 + \alpha c_0 e^{u},
$$

De esta forma, todos los términos son del orden de uno y las poblaciones resultantes son siempre positivas por construcción.

**Condición inicial impuesta directamente.** Se reescala el tiempo a $\tau = t/T \in [0, 1]$ y se expresan las salidas como:

$$
u(\tau) = \tau \thinspace N_u(\tau), \qquad v(\tau) = \tau \thinspace N_v(\tau)
$$

Como $u(0) = v(0) = 0$ se cumple exactamente, la función de pérdida tiene un único término: el residuo de las EDO. Ya no es necesario balancearlo contra una penalización adicional por incumplimiento de las condiciones iniciales.

**Características de Fourier.** En doce años ocurren dos o tres ciclos completos de depredador-presa. Entregarle a la red las funciones $\sin(k\pi\tau)$ y $\cos(k\pi\tau)$ para $k = 1, \dots, 8$, junto con $\tau$, le proporciona componentes oscilatorios desde el comienzo del entrenamiento.

**Ponderación causal.** La función de pérdida basada en los residuos trata todos los instantes de tiempo por igual. Sin embargo, la solución en el año 8 depende de que los años 0 a 7 se hayan resuelto correctamente primero. Siguiendo el enfoque de Wang, Sankaran y Perdikaris (2022), la grilla de colocación se divide en 32 segmentos, y el segmento $i$ recibe un peso de:

$$
\exp(-\varepsilon \sum_{j<i} \mathcal{L}_j)
$$

De esta manera, los segmentos posteriores adquieren mayor peso a medida que los anteriores se ajustan correctamente.

```python
r2 = self.residuals(self.tau).pow(2).sum(dim=1)
chunk_losses = torch.stack([c.mean() for c in r2.chunk(self.cfg.n_chunks)])
with torch.no_grad():
    past = torch.cumsum(chunk_losses, 0) - chunk_losses
    weights = torch.exp(-self.cfg.causal_eps * past)
loss = (weights * chunk_losses).mean()
```

La red tiene cuatro capas ocultas de 64 unidades tanh y se entrena con 2000 puntos de colocación, 6000 iteraciones de Adam y hasta 1500 iteraciones de L-BFGS.

El valor de $\varepsilon$ requirió algunos ajustes. Con $\varepsilon = 0.1$, los segmentos posteriores recibían prácticamente cero peso desde la primera iteración y el entrenamiento se estancaba. En cambio, $\varepsilon = 0.01$ funcionó para todos los escenarios.

![Arquitectura de la red]({{ '/figures/diagram_network.png' | relative_url }})

El diagrama reúne todos estos componentes. El tiempo ingresa una sola vez, se transforma en 17 características de Fourier y atraviesa las capas densas. Al final, $\tau$ vuelve a multiplicar las salidas para garantizar que no se viole la condición inicial. El último paso transforma las poblaciones logarítmicas en cantidades de conejos y zorros.

## 2.1 Sin interacción

![Sin interacción]({{ '/figures/fig1_no_interaction.png' | relative_url }})

Con $\alpha = 0$, el sistema se separa en dos exponenciales independientes:

$$
c(t) = 100 \thinspace e^{2t}, \qquad z(t) = 100 \thinspace e^{-t}
$$

Después de un año tenemos 739 conejos y 37 zorros, una proporción de $e^3 \approx 20$.

Los conejos hacen lo que mejor saben hacer y multiplican su población por $e^2 \approx 7.4$ en un año. Mientras tanto, los zorros no tienen acceso a alimento y pierden la mitad de su población en $\ln 2 \approx 0.69$ años.

RK4, la solución analítica y la PINN se superponen hasta la precisión del gráfico. El error relativo L2 de la PINN es de $3 \times 10^{-6}$.

## 2.2 Interacción, partiendo de 300 conejos y 150 zorros

![Escenario 2.2]({{ '/figures/fig2_case22_time.png' | relative_url }})

Ninguna de las dos especies se extingue ni crece indefinidamente. Ambas poblaciones oscilan con un período de exactamente 5.0 años: los conejos varían entre 16 y 311 individuos, mientras que los zorros lo hacen entre 61 y 467. El ciclo se repite de manera idéntica.

Los zorros siempre van detrás de los conejos. La población de conejos alcanza su máximo en $t = 0.14$, mientras que los zorros lo hacen en $t = 0.84$. Los mínimos ocurren en $t = 2.13$ para los conejos y $t = 4.05$ para los zorros.

Un aumento en la población de conejos proporciona alimento para los zorros, cuya población comienza a crecer. Luego, los zorros reducen la cantidad de conejos y, al quedarse sin alimento, también empiezan a disminuir. Con menos depredadores, los conejos vuelven a recuperarse.

Las líneas punteadas indican los valores de equilibrio: 100 conejos y 200 zorros. Ambas curvas oscilan alrededor de estos valores sin llegar a estabilizarse, ya que el modelo no contempla amortiguamiento y $H$ determina la amplitud de manera permanente.

## 2.3 Interacción, partiendo de 15 conejos y 22 zorros

![Escenario 2.3]({{ '/figures/fig3_case23_time.png' | relative_url }})

El ciclo tiene la misma forma, pero sus oscilaciones son mucho más amplias. La escala logarítmica permite visualizar mejor el comportamiento.

Con apenas 22 zorros, los 15 conejos crecen prácticamente sin restricciones hasta alcanzar 656 individuos en $t = 2.2$. Los zorros siguen el mismo comportamiento y llegan a 860 en $t = 2.7$. Sin embargo, el colapso posterior reduce la población de conejos hasta apenas **0.94** individuos en $t = 4.3$.

El período también se extiende a 6.6 años, más que en el escenario 2.2, ya que las órbitas más grandes alrededor de un centro de Lotka-Volterra requieren más tiempo para completarse.

La órbita sigue siendo cerrada y, en el modelo continuo, los conejos se recuperan. El problema es que llegan a una población inferior a un individuo. Entre $t = 4.08$ y $t = 4.60$, y nuevamente entre $t = 10.70$ y $t = 11.22$, la población de conejos cae por debajo de un individuo.

En un ecosistema real, una población que llega a cero conejos permanece en cero. Por lo tanto, la interpretación realista de este escenario es que los conejos se extinguirían alrededor del cuarto año, seguidos por los zorros, que terminarían muriendo por falta de alimento, tal como ocurre en el escenario 2.1.

El modelo trata las poblaciones como cantidades continuas, y esa suposición deja de ser válida cuando las oscilaciones alcanzan valores tan pequeños.

![Plano de fase]({{ '/figures/fig4_phase.png' | relative_url }})

El plano de fase permite comparar ambas ejecuciones. Cada condición inicial se encuentra sobre su propia curva de nivel cerrada de $H$, alrededor del equilibrio $(100, 200)$. Partir de (15, 22) sitúa al sistema en una órbita mucho más grande que partir de (300, 150), lo suficientemente grande como para cruzar a la izquierda de $c = 1$.

Las predicciones de la PINN (círculos vacíos) se superponen con las órbitas obtenidas mediante RK4 en ambos casos.

## RK4 frente a la PINN

| escenario | error relativo L2, conejos | error relativo L2, zorros | pérdida física final | tiempo de entrenamiento |
|---|---|---|---|---|
| 2.1 | 3.4e-06 | 3.1e-06 | 2.7e-07 | 200 s |
| 2.2 | 2.0e-04 | 1.5e-04 | 4.9e-05 | 135 s |
| 2.3 | 7.1e-04 | 5.3e-04 | 8.6e-05 | 266 s |
| 2.2 sin ponderación causal | 8.5e-04 | 6.3e-04 | 6.6e-04 | 255 s |

Los errores corresponden a las normas L2 relativas sobre toda la grilla temporal, medidas respecto de RK4. El entrenamiento se ejecutó en la CPU de un laptop utilizando PyTorch.

![Error de la PINN]({{ '/figures/fig5_pinn_error.png' | relative_url }})

El error puntual de la PINN crece lentamente con el tiempo: comienza alrededor de $10^{-5}$ durante el primer año y alcanza unos pocos $10^{-4}$ (escenario 2.2) o $10^{-3}$ (escenario 2.3) hacia el final de la simulación.

La condición inicial solo influye en los tiempos posteriores a través del residuo de las ecuaciones. Por lo tanto, un pequeño error al comienzo puede propagarse y desplazar toda la trayectoria posterior. A diferencia de RK4, tampoco existe un tamaño de paso que podamos reducir para controlar directamente este error.

Los errores alcanzan sus máximos en los puntos donde la solución cambia más rápidamente, alrededor del colapso de los conejos y del máximo de los zorros.

![Pérdida de la PINN]({{ '/figures/fig6_pinn_loss.png' | relative_url }})

Las curvas de pérdida muestran buena parte de lo que ocurre durante el entrenamiento.

El escenario 2.1, que no tiene interacción entre especies, converge prácticamente de inmediato. Los escenarios oscilatorios avanzan mucho más lentamente con Adam, y el escenario 2.3 apenas logra bajar de una pérdida de 1 después de 6000 iteraciones.

Luego entra L-BFGS, que reduce la pérdida del escenario 2.3 desde aproximadamente 1 hasta menos de $10^{-4}$, mientras que en el escenario 2.2 consigue reducirla otros dos órdenes de magnitud. La mayor parte de esta mejora ocurre durante las primeras cientos de evaluaciones.

Adam encuentra una región adecuada del espacio de parámetros y L-BFGS refina la solución. Esta combinación es habitual en la literatura sobre PINNs y, en este caso, resulta esencial.

La ponderación causal resultó ser útil, aunque no decisiva. Sin ella, el escenario 2.2 también converge a una solución visualmente idéntica, pero con un error cuatro veces mayor y una pérdida final trece veces superior.

Las ejecuciones más cortas mostraron una diferencia más evidente: la red sin ponderación dejaba un residuo considerable durante el primer año y ajustaba el resto del horizonte temporal alrededor de ese error.

## Una red neuronal sin física

Que la PINN reproduzca los resultados de RK4 no demuestra, por sí solo, que la física esté haciendo el trabajo. Una red entrenada directamente con datos podría conseguir resultados similares.

Para comprobarlo, entrené un modelo de referencia que mantiene exactamente los mismos componentes (arquitectura, salidas logarítmicas, condición inicial impuesta, semilla y configuración del optimizador), pero reemplaza la pérdida basada en residuos por un error cuadrático medio respecto de las poblaciones observadas.

Las observaciones corresponden a los estados calculados mediante RK4, sin ruido. Es decir, estamos entregándole al modelo basado en datos las condiciones más favorables posibles.

![Pipelines de entrenamiento]({{ '/figures/diagram_training.png' | relative_url }})

Se consideran dos escenarios de disponibilidad de datos, que representan situaciones habituales.

- Un censo cada seis meses durante los doce años completos proporciona 25 puntos, y la red debe interpolar los valores entre ellos.
- Un censo mensual durante los primeros seis años proporciona 73 puntos, y la red debe predecir por su cuenta los años 6 a 12.

La comparación utiliza los escenarios 2.2 y 2.3, ya que el escenario 2.1 no tiene oscilaciones que puedan representar un desafío para la red.

![Red entrenada solo con datos]({{ '/figures/fig8_datafit.png' | relative_url }})

Todas las ejecuciones del modelo de referencia ajustan sus observaciones prácticamente a la perfección, con pérdidas finales entre $10^{-8}$ y $5 \times 10^{-7}$. Sin embargo, las curvas cuentan una historia diferente.

Con el censo semestral, la red pasa por todos los puntos observados y aun así sobreestima el máximo de zorros del escenario 2.2: predice 613 en lugar de 467. En el escenario 2.3, estima un máximo de 1380 conejos en lugar de 656.

Estos máximos duran apenas unos meses. Un censo cada seis meses no los captura adecuadamente, y la función de pérdida basada exclusivamente en datos no impone ninguna restricción sobre lo que ocurre entre las observaciones.

Con seis años de datos mensuales, el ajuste dentro del intervalo observado es bueno (errores alrededor de $10^{-3}$), pero la predicción se desmorona inmediatamente después de la última observación.

En el escenario 2.2, los zorros llegan a 114 000 mientras que los conejos caen a 0.002. En el escenario 2.3, los conejos alcanzan los 18 millones.

La red aprendió la forma de una curva, pero no el mecanismo que la produce. Por lo tanto, fuera del intervalo observado, sigue el comportamiento que sus pesos terminan imponiendo.

| escenario | modelo | observaciones | error en años observados | error en años 6 a 12 | tiempo de entrenamiento |
|---|---|---|---|---|---|
| 2.2 | PINN | 0 | (sin datos) | 3.2e-04 | 135 s |
| 2.2 | solo datos, censo cada 6 meses | 25 | 7.4e-02 | 2.6e-02 | 8 s |
| 2.2 | solo datos, primeros 6 años mensuales | 73 | 1.0e-03 | 9.9e+01 | 9 s |
| 2.3 | PINN | 0 | (sin datos) | 1.0e-03 | 266 s |
| 2.3 | solo datos, censo cada 6 meses | 25 | 4.5e-01 | 5.9e-01 | 9 s |
| 2.3 | solo datos, primeros 6 años mensuales | 73 | 1.8e-03 | 1.9e+04 | 8 s |

Los errores corresponden a las normas L2 relativas respecto de RK4, considerando el peor resultado entre ambas especies. Durante los primeros seis años, la PINN alcanza errores de $6 \times 10^{-5}$ (escenario 2.2) y $1 \times 10^{-4}$ (escenario 2.3), superando incluso al modelo de referencia mensual en el intervalo donde este último dispone de datos.

![Comparación de errores]({{ '/figures/fig9_error_comparison.png' | relative_url }})

La PINN gana en ambas pruebas, aunque la diferencia depende del problema.

Al interpolar entre observaciones poco frecuentes, su error es aproximadamente entre 350 y 650 veces menor. Al predecir años para los que no existen observaciones, la diferencia llega a entre cinco y siete órdenes de magnitud. La razón es simple: las ecuaciones imponen restricciones en cada instante, mientras que los datos solamente lo hacen en los momentos en que fueron recopilados.

El modelo basado exclusivamente en datos tiene, eso sí, dos ventajas. Primero, su entrenamiento es entre 15 y 30 veces más rápido, ya que su función de pérdida no requiere calcular derivadas. Segundo, no necesita conocer las ecuaciones del sistema, algo importante cuando se desconoce el mecanismo que genera los datos.

Sin embargo, cuando las ecuaciones sí son conocidas, su información tiene mucho más valor que unas pocas decenas de observaciones. El siguiente paso natural sería combinar ambos enfoques mediante una función de pérdida que utilice la física para restringir la forma de la solución y los datos para estimar parámetros como $\alpha$.

## Comentarios del experimento

Para un sistema de EDO de dos dimensiones con parámetros conocidos, no hay ninguna razón para elegir la red neuronal. El interés de este pequeño experimento está en otra parte: la PINN produce una función diferenciable y continua del tiempo, obtenida exclusivamente a partir de las ecuaciones. Además, la misma función de pérdida permite incorporar observaciones ruidosas o tratar parámetros desconocidos, como $\alpha$, como variables entrenables. Un integrador tradicional necesitaría un proceso de optimización externo para hacer lo mismo.

Llegar a estos resultados requirió la transformación logarítmica, la imposición directa de las condiciones iniciales, las características de Fourier y un optimizador de segundo orden. Cada uno de estos componentes nos recuerda que una red neuronal necesita tanto conocimiento del problema como el que requiere un integrador como RK4.

Los resultados de las poblaciones, por otro lado, no dependen del método utilizado.

Sin interacción, los conejos crecen exponencialmente y los zorros mueren de hambre. Con interacción, ambas especies oscilan indefinidamente alrededor de 100 conejos y 200 zorros, con un ciclo moderado de cinco años cuando se parte de 300 conejos y 150 zorros.

En cambio, al partir de 15 conejos y 22 zorros, las oscilaciones son tan pronunciadas que la población de conejos cae por debajo de un individuo. En un ecosistema real, esto terminaría provocando la extinción de ambas especies.

**Referencia.** S. Wang, S. Sankaran y P. Perdikaris, *Respecting causality is all you need for training physics-informed neural networks*, arXiv:2203.07404 (2022).

# Reflexiones finales

* Construir un hábito toma tiempo. No siempre tenemos ganas de hacer las cosas, pero desarrollar cierta consistencia permite mantener actividades que de otra manera terminaríamos abandonando.
* Creo que me ha ayudado ser bastante reflexivo y observador, especialmente con temas que me llamaron la atención hace años y a los que en su momento no les vi demasiada utilidad. Sin embargo, más de diez años después, disfruto retomándolos e intentando innovar dentro de mi dominio.
* Conocer el modelo interno de un sistema, o al menos tener una noción de su dinámica, es mucho más útil que simplemente tirar una chorrera de datos a la juguera y esperar que salga algo de ahí. La estadística no lo es todo. Los sistemas dinámicos tienen propiedades intrínsecas que no se pueden reducir únicamente a los datos observados: también importa entender cómo interactúan sus componentes y cómo se relacionan con el mundo.
* Finalmente, y lo más importante, si te sales del "meta-juego" tomas un riesgo, si lo haces bien puede haber una recompensa gigante...