"""Resolve operations against verified, local capability records. Never execute a submission."""
import re

from .calculations import match_calculations, match_exact, needs_prerequisites
from .demands import RECIPES, extract_demands
from .methods import PATTERNS, supplemental_labels, normalize
from .references import is_reference
from .scope import classify as classify_noncomputational
from .operation_semantics import infer_operation_labels

# Resolve a radar request as a whole before generic words such as
# "thresholds", "averaging" or "unwrap" can satisfy only part of it.
_RADAR_REQUEST = re.compile(
    r'^\s*(?:select\s+SBAS\s+pairs|multilook\s+(?:already\s+)?coregistered\s+SLCs?'
    r'|unwrap\s+(?:the\s+)?(?:interferometric\s+)?phase\s+and\s+estimate\b'
    r'|(?:perform|run)\s+(?:weighted\s+)?SBAS\s+time[- ]series\s+inversion'
    r'|(?:form|generate)\s+(?:complex\s+)?interferograms?\s+from\s+(?:already\s+)?coregistered'
    r'|estimate\s+local\s+interferometric\s+coherence'
    r'|(?:apply|perform|run)\s+(?:the\s+)?Goldstein'
    r'|convert\s+unwrapped\s+phase\s+to\s+LOS'
    r'|remove\s+supplied\s+topographic\s+phase'
    r'|unwrap\s+(?:the\s+)?(?:wrapped\s+)?(?:interferometric\s+)?phase\s+using\s+SNAPHU'
    r'|apply\s+(?:a\s+)?\d+\s*[x×]\s*\d+\s+Gaussian\s+speckle\s+filter)\b', re.I)


# Keep specific estimators separate from their generic families.
_RULES = {
    'ndvi': (r'\b(?:ndvi|normalized difference vegetation index)\b|归一化植被指数','eolearn.features.NormalizedDifferenceIndexTask'),
    'flow_accumulation': (r'\bflow accumulation\b|汇流累积','pysheds.grid.Grid.accumulation'),
    'flow_direction': (r'\bflow direction\b|流向计算','pysheds.grid.Grid.flowdir'),
    'hilbert': (r'\bhilbert (?:transform|phase|envelope)|希尔伯特变换','scipy.signal.hilbert'),
    'entropy': (r'\b(?:shannon )?entropy\b|信息熵','scipy.stats.entropy'),
    'histogram': (r'\bhistograms?\b|直方图','numpy.histogram'),
    'fft': (r'\b(?:fft|fourier transform)\b|傅里叶变换','numpy.fft.fft'),
    'variance': (r'\bvariance\b|计算方差','numpy.var'),
    'residual': (r'\b(?:residuals?|compute (?:the )?difference|calculate (?:the )?difference)\b|残差','numpy.subtract'),
    'peak': (r'\b(?:detect|extract|locate|find) peaks?\b|峰值检测','scipy.signal.find_peaks'),
    'mae': (r'\b(?:mae|mean absolute error)\b|平均绝对误差','sklearn.metrics.mean_absolute_error'),
    'lisa': (r'\b(?:local moran|lisa)\b|局部莫兰','esda.Moran_Local'),
    'detrend': (r'\bdetrend\w*|去趋势','scipy.signal.detrend'),
    'stack': (r'\bstack(?:ing)?\b|堆叠','numpy.stack'),
    'gradient': (r'\b(?:spatial gradient|compute gradients?)\b|梯度计算','numpy.gradient'),
    'rank': (r'\brank (?:the |all )?(?:values|observations)\b|秩变换','scipy.stats.rankdata'),
    'seasonal_decomposition': (r'\bseasonal decomposition\b|季节分解','statsmodels.tsa.seasonal.seasonal_decompose'),
    'confusion_matrix': (r'\bconfusion matrix\b|混淆矩阵','sklearn.metrics.confusion_matrix'),
    'nearest_join': (r'\bnearest (?:neighbor )?join\b','geopandas.sjoin_nearest'),
    'segmentation': (r'\b(?:slic|superpixel segmentation)\b','skimage.segmentation.slic'),
    'sum': (r'\b(?:sum|summing|summation|summed|cumulative total)\b|求和|累加', 'numpy.sum xarray.DataArray.sum'),
    'mean': (r'\b(?:mean(?! (?:squared|absolute) error)|averag(?:e|ing))\b|均值|平均值', 'numpy.mean xarray.DataArray.mean'),
    'median': (r'\bmedian\b|中位数', 'numpy.median xarray.DataArray.median'),
    'std': (r'\b(?:standard deviation|std)\b|标准差', 'numpy.std'),
    'quantile': (r'\b(?:quantile|percentile)s?\b|分位数', 'numpy.percentile'),
    'count': (r'\b(?:count|tally|counting)\b|计数|统计.*天数', 'numpy.count_nonzero xarray.DataArray.count'),
    'rolling': (r'\b(?:rolling|moving|sliding) (?:\w+ ){0,3}(?:windows?|averages?|mean|sum)\b|滑动窗口', 'xarray.DataArray.rolling'),
    'threshold': (r'\b(?:threshold(?:ing|s)?|binarize|discretiz\w*)\b|阈值', 'numpy.where'),
    'lag': (r'\b(?:lagged|time lag|shift)\b|滞后', 'xarray.DataArray.shift'),
    'difference': (r'\b(?:subtract|first differences?|differencing|anomal(?:y|ies))\b|求差|距平', 'numpy.subtract'),
    'ratio': (r'\b(?:divide|ratio|normalized difference)\b|比值', 'numpy.divide'),
    'spearman': (r'\bspearman\w*\b|斯皮尔曼', 'scipy.stats.spearmanr'),
    'pearson': (r'\bpearson\w*\b|皮尔逊', 'scipy.stats.pearsonr numpy.corrcoef'),
    'kendall': (r'\bkendall(?:tau|.s tau)?\b|肯德尔', 'scipy.stats.kendalltau'),
    'moran': (r"\bmoran(?:'s|’s)?\b|空间自相关|莫兰", 'esda.Moran'),
    'spatial_autocorrelation': (r'\bspatial auto[ -]?correlation\b', 'esda.Moran esda.Geary'),
    'geary': (r'\bgeary\b', 'esda.Geary'),
    't_test': (r'\bt[ -]?test\b|t检验', 'scipy.stats.ttest_ind'),
    'paired_test': (r'\bpaired t[ -]?test\b|配对t检验', 'scipy.stats.ttest_rel'),
    'anova': (r'\banova\b|方差分析', 'scipy.stats.f_oneway'),
    'wilcoxon': (r'\bwilcoxon\b', 'scipy.stats.wilcoxon'),
    'mann_whitney': (r'\bmann.Whitney\b', 'scipy.stats.mannwhitneyu'),
    'bootstrap': (r'\bbootstrapp?\w*\b|自助法', 'scipy.stats.bootstrap'),
    'permutation': (r'\bpermutation (?:test|inference)|置换检验', 'scipy.stats.permutation_test'),
    'linear_regression': (r'\b(?:linear regression|OLS|ordinary least squares)\b|线性回归', 'sklearn.linear_model.LinearRegression scipy.stats.linregress'),
    'logistic_regression': (r'\b(?:logistic regression|logit)\b|逻辑回归', 'sklearn.linear_model.LogisticRegression'),
    'mixed_model': (r'\bmixed[ -]effects?\b|混合效应', 'statsmodels.regression.mixed_linear_model.MixedLM'),
    'forest': (r'\brandom[ -]?forest\w*\b|随机森林', 'sklearn.ensemble.RandomForestRegressor sklearn.ensemble.RandomForestClassifier'),
    'pca': (r'\b(?:pca|principal component analysis)\b|主成分分析', 'sklearn.decomposition.PCA'),
    'cross_validation': (r'\bcross[ -]?validat\w*|交叉验证', 'sklearn.model_selection.cross_val_score'),
    'rmse': (r'\b(?:rmse|mse|mean squared error)\b|均方误差', 'sklearn.metrics.mean_squared_error'),
    'auc': (r'\b(?:roc[ -]?)?auc\b', 'sklearn.metrics.roc_auc_score'),
    'spatial_join': (r'\bspatial join\b|空间连接', 'geopandas.sjoin'),
    'mask': (r'\bmask(?:ing|ed|s)?\b|掩膜', 'numpy.where rasterio.mask.mask'),
    'buffer': (r'\bbuffer(?:s|ing|ed)?\b|缓冲区', 'shapely.buffer'),
    'clip': (r'\bclip(?:ping)?\b|裁剪', 'geopandas.clip rasterio.mask.mask'),
    'distance': (r'\b(?:distance to|compute distances?)\b|计算距离', 'shapely.distance'),
    'load_vector': (r'\b(?:load|read|open) (?:\w+ ){0,3}(?:shapefiles?|geojson|polygons?)\b|读取矢量', 'geopandas.read_file'),
    'read_csv': (r'\b(?:load|read|open) (?:\w+ ){0,3}csv\b', 'pandas.read_csv'),
    'raster_access': (r'\b(?:load|read|open|access) (?:\w+ ){0,4}(?:geotiff|raster)s?\b|读取栅格', 'rasterio.open'),
    'spatial_resampling': (r'\b(?:resampl\w+ .*grid|spatial resampling|bilinear resampling)\b|空间重采样', 'rasterio.warp.reproject'),
    'kriging': (r'\bkriging\b|克里金', 'skgstat.OrdinaryKriging'),
    'zonal_statistics': (r'分区统计', 'rasterstats.zonal_stats rasterstats.gen_zonal_stats'),
    'reprojection': (r'重投影', 'rasterio.warp.reproject'),
    'correlation': (r'相关系数|相关分析', 'scipy.stats.pearsonr scipy.stats.spearmanr'),
    'regression': (r'回归分析', 'sklearn.linear_model.LinearRegression statsmodels.regression.linear_model.OLS'),
    'visualization': (r'可视化|绘图', 'matplotlib.pyplot.plot'),
}
_GENERIC = {
    'data_access':'xarray.open_dataset rasterio.open geopandas.read_file',
    'scaling':'sklearn.preprocessing.StandardScaler',
    'group_comparison':'scipy.stats.ttest_ind scipy.stats.f_oneway',
    'point_sampling':'rasterstats.point_query',
    'classification':'sklearn.ensemble.RandomForestClassifier',
    'clustering':'sklearn.cluster.KMeans',
    'interpolation':'scipy.interpolate.griddata xarray.DataArray.interp',
    'aggregation':'xarray.DataArray.groupby',
    'data_join':'pandas.merge pandas.DataFrame.merge',
    'resampling':'xarray.DataArray.resample',
    'rasterization':'rasterio.features.rasterize',
    'vectorization':'shapely.polygonize',
    'spatial_accessibility':'access.fca.two_stage_fca',
}


_PATTERNS = {k: re.compile(pattern,re.I) for k,(pattern,_) in _RULES.items()}
_CAPABILITIES = {**_GENERIC, **{k:v for k,(_,v) in _RULES.items()}}
_RECIPES = {key: recipe for key, _, recipe in PATTERNS}
_SPECIFIC = {
    'correlation': {'spearman','pearson','kendall','moran','geary','spatial_autocorrelation'},
    'group_comparison': {'t_test','paired_test','anova','mann_whitney','wilcoxon'},
    'regression': {'forest','linear_regression','logistic_regression','mixed_model'},
    'classification': {'forest','logistic_regression'},
    'moran': {'lisa'}, 'data_join': {'spatial_join','nearest_join'}, 'spatial_autocorrelation': {'moran','geary'},
    'data_access': {'raster_access','read_csv','load_vector'}, 'resampling': {'spatial_resampling','bootstrap'},
    'interpolation': {'kriging'}, 't_test': {'paired_test'},
}


def operation_labels(text):
    text = str(text).replace('_',' ')
    labels = infer_operation_labels(text) | {k for k,p in _PATTERNS.items() if p.search(text)}
    for generic, specific in _SPECIFIC.items():
        if specific & labels:
            labels.discard(generic)
    if 'forest' in labels and re.search(r'classif|分类',text,re.I):
        labels.remove('forest')
        labels.add('classification')
    if 'correlation' in labels and re.search(r'\bcross[ -]correlation\b', text, re.I):
        labels.remove('correlation')
        labels.add('cross_correlation')
    return sorted(labels or supplemental_labels(text))


def counts_as_operation(result):
    """Apply the same denominator to diagnostics and to the RC decision."""
    return result['operation_status'] not in {'reference_only', 'non_computational'}


def assess_step(raw, number, functions, *, earlier=(), proposal=None):
    step = raw if isinstance(raw,dict) else {'description':raw}
    hint = step.get('implementation_hint')
    named = str(hint.get('function_name') or '') if isinstance(hint,dict) else ''
    constraints = step.get('operation_constraints')
    constraints = constraints if isinstance(constraints,dict) else {}
    required = constraints.get('required_operation') or step.get('required_operation')
    text = ' '.join(str(step.get(k) or '') for k in ('step_name','step','description','operation'))
    if is_reference(step):
        return {'step_id':step.get('id',number), 'declared_function':None,
                'operations':[], 'operation_status':'reference_only',
                'operation_source':'bibliography', 'score':None,
                'reachability_passed':False, 'operation_compatible':False}
    reason = classify_noncomputational(step, earlier=earlier, proposal=proposal)
    if reason:
        return {'step_id':step.get('id',number), 'declared_function':None,
                'operations':[], 'operation_status':'non_computational',
                'operation_source':'scope', 'exclusion_reason':reason, 'score':None,
                'reachability_passed':False, 'operation_compatible':False}
    source = 'required_operation' if required else 'step_description'
    if isinstance(required, str) and normalize(required).lower() == 'catalog search' and re.search(
            r'\b(?:GEE|earth engine|asset|GLDAS)\b', text, re.I):
        required = 'gee catalog search'
        source = 'required_operation_with_context'
    if isinstance(required, str) and normalize(required).lower() in {
            'statistical analysis', 'data processing', 'data analysis', 'statistical test'}:
        source = 'step_description_fallback'
        required = None
    operations = required if isinstance(required,list) else [required or text]
    labels = set()
    extracted = {}
    for operation in operations:
        for part in (re.split(r';\s*(?=\S)', str(operation).strip().rstrip(';')) if required else [operation]):
            explicit = str(part).strip().removesuffix("()")
            if explicit and functions.get(explicit, {}).get('pip_verified'):
                labels.add(('catalog_operation', explicit))
                continue
            # A complete named operation takes priority over generic words
            # such as "mean" in "mean silhouette score".
            exact = match_exact(str(part).strip())
            if exact:
                method, fn = exact
                key = 'calculation_' + method
                extracted[key] = {'source': 'calculation', 'evidence': str(part).strip()}
                labels.add(('semantic_' + key, fn))
                continue
            request = part if required else (step.get('description') or step.get('step')
                                             or step.get('operation') or step.get('step_name') or '')
            radar = _RADAR_REQUEST.match(str(request))
            contextual = needs_prerequisites(str(request), step)
            found = set() if radar or contextual else set(operation_labels(part))
            if required and found:
                found.update(supplemental_labels(part))
            if not found:
                demands = {} if radar or contextual else extract_demands(step, part, explicit=bool(required))
                for label, trace in demands.items():
                    extracted.setdefault(label, trace)
                    for function in RECIPES[label].split():
                        labels.add(('semantic_' + label, function))
                if demands:
                    continue
                sources = {}
                recipes = match_calculations(step, part, explicit=bool(required),
                                             earlier=earlier, proposal=proposal, sources=sources)
                if radar:
                    recipes = {k: v for k, v in recipes.items() if k.startswith('sar_')}
                for method, (components, passage) in recipes.items():
                    key = 'calculation_' + method
                    extracted.setdefault(key, {'source':'calculation', 'evidence':passage})
                    if method in sources:
                        extracted[key]['prerequisites'] = sources[method]
                    labels.update(('semantic_' + key, fn) for fn in components)
                if recipes:
                    continue
            for label in found or ['unresolved_operation']:
                for options in _RECIPES.get(label, [_CAPABILITIES.get(label, '')]):
                    if label in {'subtraction', 'difference'} and re.search(
                            r'\b(?:gee|earth engine)\b', str(constraints.get('required_input_semantics')), re.I):
                        options = 'ee.Image.subtract'
                    if label == 'zonal_statistics' and re.search(
                            r'grouped by (?:land cover|raster) class', str(part), re.I):
                        options += ' xarray.Dataset.groupby'
                    labels.add((label, options))
    blocked = constraints.get('forbidden_function_names') or []
    if isinstance(blocked,str):
        blocked = [blocked]
    forbidden = {str(name).casefold() for name in blocked}
    # A declared implementation is a hint only. Evaluate all identified operations.
    evidence = []
    for label, candidates in sorted(labels):
        options = candidates.split()
        if named in options:
            options = [named] + [x for x in options if x != named]
        entry = next((functions[x] for x in options if x in functions
                      and functions[x].get('pip_verified') and x.casefold() not in forbidden
                      and x.rsplit('.',1)[-1].casefold() not in forbidden),None)
        evidence.append({'operation':label, 'function':entry['function_name'] if entry else None,
                         'package':entry.get('package') if entry else None,
                         'source':entry.get('source_type') if entry else None})
    ok = bool(evidence) and all(item['function'] for item in evidence)
    status = 'supported' if ok else 'unresolved_operation' if ('unresolved_operation', '') in labels else 'unverified_tool'
    return {'step_id':step.get('id',number), 'declared_function':named or None,
            'operations':evidence, 'operation_status':status,
            'operation_source':source,
            **({'extracted_demands': extracted} if extracted else {}),
            'score':float(ok), 'reachability_passed':ok, 'operation_compatible':ok}
