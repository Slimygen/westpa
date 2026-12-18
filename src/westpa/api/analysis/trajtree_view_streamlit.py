import streamlit as st
import numpy as np
import westpa.api as we
import networkx as nx
from matplotlib import colormaps
import sys


def convert_prob(weight, temperature, prob_unit):
    if prob_unit == 'kcal/mol':
        return (-1.987204259e-3) * temperature * np.log(weight)
    if prob_unit == 'kT':
        return -np.log(weight)
    return weight


def set_rerun_layout_to_true():
    st.session_state.rerun_layout = True


# {SegmentPointer(n_iter=1, seg_id=0): (912.2, 666.0), SegmentPointer(n_iter=1, seg_id=1): (6011.2, 666.0)

if __name__ == '__main__':
    st.set_page_config(layout='wide')
    traj_tree = we.TrajectoryTree(sys.argv[1], load_auxdata=True)
    render_tree = st.sidebar.button('Render Tree')
    if not hasattr(st.session_state, 'rerun_layout'):
        st.session_state['rerun_layout'] = True
    starting_iteration = st.sidebar.number_input(
        'Initial Iteration',
        min_value=1,
        max_value=traj_tree.n_iters,
        value=max(traj_tree.n_iters - 9, 1),
        on_change=set_rerun_layout_to_true,
    )
    offset = st.sidebar.number_input(
        'Stride for Reading in Iterations',
        min_value=1,
        max_value=max(1, traj_tree.n_iters - starting_iteration),
        value=1,
        on_change=set_rerun_layout_to_true,
    )
    max_final_iteration = (offset * ((traj_tree.n_iters - starting_iteration) // offset)) + starting_iteration
    final_iteration = st.sidebar.number_input(
        'Final Iteration',
        min_value=starting_iteration,
        max_value=max_final_iteration,
        value=max_final_iteration,
        step=offset,
        on_change=set_rerun_layout_to_true,
    )
    print(st.session_state.rerun_layout)
    iterations = [starting_iteration, final_iteration]
    pcoord_data = traj_tree.get_segment(1, 0).pcoord
    num_frames = len(pcoord_data)
    pcoord_num_dim = len(pcoord_data[-1])
    color_by = st.sidebar.selectbox('Color By', ['Weight', 'Pcoord', 'Auxdata', 'Correlation', 'Parents'], 0)
    if (color_by == 'Correlation') or (color_by == 'Parents'):
        cmap_str = st.sidebar.selectbox('Colormap', list(colormaps.keys()), 84)
    else:
        cmap_str = st.sidebar.selectbox('Colormap', list(colormaps.keys()), 3)
    cmap = colormaps[cmap_str]
    color_num = 3
    if color_by == 'Pcoord':
        color_dim = st.sidebar.selectbox('Pcoord Dimension to Color By', list(range(pcoord_num_dim)))
        color_num += color_dim + 1
    elif color_by == 'Correlation':
        tau = st.sidebar.number_input('Tau (ps)', value=100.0)
        correlation_length = st.sidebar.number_input('Correlation Length (ps)', value=500.0)
        num_look_back = int(correlation_length / tau)
        color_iteration = st.sidebar.number_input(
            'Which Iteration is Being Colored?', min_value=iterations[0], max_value=iterations[1], value=iterations[1]
        )
        color_num += pcoord_num_dim + 1
    elif color_by == 'Parents':
        parent_iteration = st.sidebar.number_input(
            'Which Iteration are the Parents in?', min_value=1, max_value=iterations[1], value=1
        )
        color_num += pcoord_num_dim + 1
    elif color_by == 'Auxdata':
        auxdata_colorby = st.sidebar.selectbox('What Auxdata to Color By', list(traj_tree.get_segment(1, 0).data.keys()), 0)
        auxdata_frame = st.sidebar.selectbox('Sub Tau Frame to Color Auxdata By', list(range(num_frames)), num_frames - 1)
        auxdata_colorby_shape = traj_tree.get_segment(1, 0).data[auxdata_colorby].shape
        num_extra_dims = len(auxdata_colorby_shape) - 1
        auxdata_extra_color_dims = []
        for i in range(num_extra_dims):
            auxdata_extra_color_dims.append(
                st.sidebar.selectbox(f'{auxdata_colorby} Dimension {i} to Color By', list(range(auxdata_colorby_shape[i + 1])))
            )
        color_num += pcoord_num_dim + 1
    prob_unit = st.sidebar.selectbox('Probability Unit', ['kcal/mol', 'kT', 'Weight'])
    if prob_unit == 'kcal/mol':
        temperature = st.sidebar.number_input('Temperature', min_value=0.0, value=298.0)
    else:
        temperature = 298.0
    pcoord_frame = st.sidebar.selectbox('Sub Tau Frame to Display Pcoord Data', list(range(num_frames)), num_frames - 1)
    rerun_layout_ran = False
    if render_tree and st.session_state.rerun_layout:
        prog_bar = st.progress(0, text='Loading Data From HDF5 File')
        st.session_state['G'] = traj_tree.to_networkx(
            first_iter=iterations[0], last_iter=iterations[1], stride=offset, roots=None, copy=True
        )
        prog_num = 0
        total_num = float(len(st.session_state.G.edges) + len(st.session_state.G.nodes))
        if not st.session_state.G.edges:
            total_num += len(st.session_state.G.nodes)
            for i in st.session_state.G.nodes:
                curr_seg = traj_tree.get_segment(i.n_iter, i.seg_id)
                parent_seg = traj_tree.parent(curr_seg, offset)
                if parent_seg:
                    parent_key = we.analysis.trajtree.SegmentPointer(parent_seg.n_iter, parent_seg.seg_id)
                    if parent_key in st.session_state.G.nodes:
                        st.session_state.G.add_edge(i, parent_key)
                        total_num += 1
                prog_num += 1
                prog_bar.progress(prog_num / total_num, text='Loading Data From HDF5 File')
        st.session_state['layout'] = nx.nx_pydot.pydot_layout(st.session_state.G, prog='dot')
        st.session_state.rerun_layout = False
        rerun_layout_ran = True
    if render_tree:
        if not rerun_layout_ran:
            prog_bar = st.progress(0, text='Loading Data From HDF5 File')
            prog_num = 0
            total_num = float(len(st.session_state.G.edges) + len(st.session_state.G.nodes))
        series = []
        data_dict = {}
        lowest_color_value = 0.0
        highest_color_value = 0.0
        if color_by == 'Correlation':
            color_lists = [[]]
        if color_by == 'Parents':
            color_lists = [[]]
            parent_list = []
        first_iter = True
        for key, value in st.session_state.layout.items():
            curr_seg = traj_tree.get_segment(key.n_iter, key.seg_id)
            prob = convert_prob(curr_seg.weight, temperature, prob_unit)
            pcoord_list = [float(i) for i in curr_seg.pcoord[pcoord_frame]]
            corr_group_num = None
            if color_by == 'Auxdata':
                corr_group_num = curr_seg.data[auxdata_colorby]
                for i in auxdata_extra_color_dims:
                    corr_group_num = corr_group_num[:, i]
                corr_group_num = float(corr_group_num[auxdata_frame])
            if color_by == 'Parents':
                if key.n_iter >= parent_iteration:
                    num_parents = key.n_iter - parent_iteration
                    curr_seg_list = [curr_seg]
                    curr_key_list = [key]
                    for i in range(num_parents):
                        try:
                            new_seg = traj_tree.parent(curr_seg_list[-1])
                            new_key = we.analysis.trajtree.SegmentPointer(new_seg.n_iter, new_seg.seg_id)
                        except AttributeError:
                            break
                        curr_seg_list.append(new_seg)
                        curr_key_list.append(new_key)
                    not_already_present = True
                    for i in range(len(parent_list)):
                        if curr_key_list[-1] == parent_list[i]:
                            not_already_present = False
                            corr_group_num = i + 1
                            color_lists[i + 1].append(key)
                            break
                    if not_already_present:
                        color_lists.append([])
                        color_lists[-1].append(key)
                        corr_group_num = len(color_lists) - 1
                        parent_list.append(curr_key_list[-1])
            if color_by == 'Correlation':
                if key.n_iter == color_iteration:
                    not_already_present = True
                    for i in range(1, len(color_lists)):
                        com_seg = traj_tree.get_segment(color_lists[i][0].n_iter, color_lists[i][0].seg_id)
                        com_seg_list = [com_seg]
                        com_key_list = [color_lists[i][0]]
                        curr_seg_list = [curr_seg]
                        curr_key_list = [key]
                        for _ in range(min(num_look_back, key.n_iter - 1)):
                            try:
                                com_seg_par = traj_tree.parent(com_seg_list[-1])
                                com_seg_par_key = we.analysis.trajtree.SegmentPointer(
                                    com_seg_list[-1].n_iter, com_seg_list[-1].seg_id
                                )
                                curr_seg_par = traj_tree.parent(curr_seg_list[-1])
                                curr_seg_par_key = we.analysis.trajtree.SegmentPointer(
                                    curr_seg_list[-1].n_iter, curr_seg_list[-1].seg_id
                                )
                            except AttributeError:
                                break
                            com_seg_list.append(com_seg_par)
                            com_key_list.append(com_seg_par_key)
                            curr_seg_list.append(curr_seg_par)
                            curr_key_list.append(curr_seg_par_key)
                        for j in curr_key_list:
                            if j in com_key_list:
                                not_already_present = False
                                corr_group_num = i
                                color_lists[i].append(key)
                                break
                        if not not_already_present:
                            break
                    if not_already_present:
                        color_lists.append([])
                        color_lists[-1].append(key)
                        corr_group_num = len(color_lists) - 1
                else:
                    color_lists[0].append(key)
            data_dict[key] = [value[0], key.n_iter, key.seg_id, prob] + pcoord_list + [corr_group_num]
            if data_dict[key][color_num] is not None:
                if first_iter:
                    lowest_color_value = data_dict[key][color_num]
                    highest_color_value = data_dict[key][color_num]
                    first_iter = False
                elif data_dict[key][color_num] < lowest_color_value:
                    lowest_color_value = data_dict[key][color_num]
                elif data_dict[key][color_num] > highest_color_value:
                    highest_color_value = data_dict[key][color_num]
            series.append({'type': 'scatter', 'z': 3, 'colorby': 'data', 'color': 'black', 'data': [data_dict[key]]})
            prog_num += 1
            prog_bar.progress(prog_num / total_num, text='Loading Data From HDF5 File')
        for i in st.session_state.G.edges:
            series.append({'type': 'line', 'z': 2, 'colorby': 'data', 'color': 'black', 'data': [data_dict[i[0]], data_dict[i[1]]]})
            prog_num += 1
            prog_bar.progress(prog_num / total_num, text='Loading Data From HDF5 File')
        color_limit_step = (highest_color_value - lowest_color_value) / 100.0
        color_limit_range = np.arange(lowest_color_value, highest_color_value + (color_limit_step / 2.0), color_limit_step)
        coloring_limits = st.sidebar.select_slider(
            'Coloring Unit Range', color_limit_range, (color_limit_range[0], color_limit_range[-1]), on_change='ignore'
        )
        v1 = '{@[1]}'
        v2 = '{@[2]}'
        v3 = '{@[3]}'
        tooltip_str = (
            f'Iteration: {v1}<br/>Segment ID: {v2}<br/>Probability: {v3} ({prob_unit})<br/>Pcoord:<br/>Frame: {pcoord_frame}'
        )
        for i in range(pcoord_num_dim):
            vn = '{' + f'@[{i + 4}]' + '}'
            tooltip_str += f'<br/>    Dimension {i}: {vn}'
        if (color_by == 'Correlation') or (color_by == 'Parents'):
            vc = '{' + f'@[{color_num}]' + '}'
            tooltip_str += f'<br/>Coloring Group: {vc}'
        if color_by == 'Auxdata':
            vc = '{' + f'@[{color_num}]' + '}'
            tooltip_str += f'<br/>{auxdata_colorby} '
            if auxdata_extra_color_dims:
                auxdata_extra_color_dims_first_iter = True
                for i in auxdata_extra_color_dims:
                    if auxdata_extra_color_dims_first_iter:
                        tooltip_str += f'({i}'
                        auxdata_extra_color_dims_first_iter = False
                    else:
                        tooltip_str += f',{i}'
                tooltip_str += '):'
            tooltip_str += f'<br/>    Frame: {auxdata_frame}<br/>    Value: {vc}'
        colors = []
        color_range = np.arange(0.0, 1.005, 0.01)
        for i in color_range:
            color_tuple = cmap(i)
            colors.append(
                f'rgba({int(color_tuple[0] * 255)},{int(color_tuple[1] * 255)},{int(color_tuple[2] * 255)},{color_tuple[3]})'
            )
        prog_bar.empty()
        st.echarts_chart(
            {
                'xAxis': {'show': False},
                'yAxis': {
                    'type': 'value',
                    'name': 'WE Iteration',
                    'nameLocation': 'center',
                    'min': iterations[0],
                    'max': iterations[1],
                },
                'visualMap': {
                    'min': coloring_limits[0],
                    'max': coloring_limits[1],
                    'orient': 'vertical',
                    'right': 10,
                    'itemHeight': 240,
                    'itemWidth': 40,
                    'precision': 2,
                    'dimension': color_num,
                    'inRange': {'color': colors},
                },
                'tooltip': {'formatter': tooltip_str},
                'series': series,
            },
        )
    traj_tree.close()
