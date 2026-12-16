set -e
cd /Users/andresriojasgarza/Desktop/FOTOS_AWKS_04/analisis_datos
S=/private/tmp/claude-501/-Users-andresriojasgarza-Desktop-FOTOS-AWKS-04/3d34ebcc-500f-4f37-a017-f4c58de86e00/scratchpad
export DATOS=$S/datos OMP_NUM_THREADS=1; V=$S/v/bin/python
$V -c "import sim_cargas as S; print('PARAMETROS', S.G['PARAMETROS_CONTACTO'], S.parametros_contacto())"
echo "== validar"; $V validar_articulo.py
echo "== calc_B"; U_MIN=555 U_MAX=630 $V calc_B.py; cp $DATOS/horas_B.pkl resultados/horas_B.pkl; $V analizar_B.py resultados > resultados/B_resumen.txt; cat resultados/B_resumen.txt
echo "== cargas"; $V correr_cargas.py resultados; $V resumir_sim.py resultados > resultados/resumen.txt; cat resultados/resumen.txt
echo "== acomodo"; $V probar_acomodo.py resultados; $V probar_reparto.py resultados
echo "== metricas"; $V metricas_reporte.py; $V figuras_reporte.py
echo "== verificacion"; $V $DATOS/verif_sim.py
echo CADENA_LISTA
