import process_data as pdc
import project_variables as pv
import model
import model_evaluation as me

if __name__ == '__main__':
    # eğitim ve test veri setlerini çekelim
    df_train_all = pdc.get_data("train")
    df_test_all = pdc.get_data("test")

    # eğitim ve test veri setlerini grpo'ya uygun konular bazında filtereleyelim bu ilk denemeydi iptal edildi sonrasında
    #df_train_filtered_by_konu = df_train_all[df_train_all['konu'].isin(pv.filter_subjects)].copy()
    #df_test_filtered_by_konu = df_test_all[df_test_all['konu'].isin(pv.filter_subjects)].copy()

    # konu seçiminden soru içeriğine göre skorlayarak filitrelemeye gittim
    scored_train_data = df_train_all.apply(pdc.is_inferential, axis=1)
    scored_test_data = df_test_all.apply(pdc.is_inferential, axis=1)

    df_train_all['reasoning_score'] = [res[0] for res in scored_train_data]
    df_train_all['is_inferential'] = [res[1] for res in scored_train_data]
    df_test_all['reasoning_score'] = [res[0] for res in scored_test_data]
    df_test_all['is_inferential'] = [res[1] for res in scored_test_data]

    # Çıkarımsal Soru ve cevapları filitrele
    df_reasoning_train = df_train_all[df_train_all['is_inferential'] == True].copy()
    df_reasoning_test = df_test_all[df_test_all['is_inferential'] == True].copy()

    #istenmeyen konuları at
    df_train_filtered_by_konu = df_reasoning_train[~df_reasoning_train['konu'].isin(pv.remove_subjects)].copy()
    df_test_filtered_by_konu = df_reasoning_test[~df_reasoning_test['konu'].isin(pv.remove_subjects)].copy()

    #veri setleri istenilen seviyede kırpma
    df_train = pdc.get_subset_data(df_train_filtered_by_konu)[0:1000][["soru", "cevap", "secenekler"]]
    df_test = pdc.get_subset_data(df_test_filtered_by_konu)[0:50][["soru", "cevap", "secenekler"]]

    #modelleri eğit
    model.model_train(df_train)

    #modelleri test et, metrikleri topla, kıyasla ve merge et
    results = me.run_evaluation_pipeline(df_test)
    selected_models, weights = me.select_best_models_for_merge(results)
    me.merge_and_save(pv.base_model_id, selected_models, weights, pv.output_dir)
