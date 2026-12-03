# Copyright 2026 50Hertz Transmission GmbH and Elia Transmission Belgium SA/NV
#
# This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
# If a copy of the MPL was not distributed with this file,
# you can obtain one at https://mozilla.org/MPL/2.0/.
# Mozilla Public License, version 2.0

"""Powsybl network helper functions."""

import logging
from typing import Optional

import numpy as np
import pandas as pd
import pypowsybl
import pypowsybl.loadflow
import pytest
from pypowsybl.loadflow import Parameters as LoadFlowParameters
from pypowsybl.network import Network
from pypowsybl.security.impl.parameters import Parameters as SecurityParameters
from pypowsybl.security.impl.security_analysis_result import SecurityAnalysisResult

from dc_plus.importing.powsybl.powsybl_import_helpers import select_a_generator_as_slack_and_run_loadflow
from dc_plus.importing.powsybl.powsybl_loadflow_parameter import get_powsybl_loadflow_parameter
from dc_plus.interfaces.jacobian_interface import JacobianInterface
from dc_plus.interfaces.jacobian_network_data import get_jacobian_data_from_network_data
from dc_plus.interfaces.network_information import NetworkInformation
from dc_plus.preprocess.create_network_data import create_network_data_pypowsybl

logger = logging.getLogger(__name__)


def powsybl_n1_analysis(
    net: Network,
    outage_grid_ids: Optional[list[str]] = None,
    monitored_voltage_level_ids: Optional[list[str]] = None,
    monitored_branch_ids: Optional[list[str]] = None,
    run_ac: bool = True,
    loadflow_parameter: Optional[LoadFlowParameters] = None,
) -> SecurityAnalysisResult:
    """Run a powsybl N-1 analysis on the network.

    This function runs a security analysis on the network, considering the specified outages and monitored elements.

    Parameters
    ----------
    net : Network
        The powsybl network to analyze.
    outage_grid_ids : Optional[list[str]], optional
        A list of IDs of the grid elements to be considered as outages. If None, all branches will be considered.
        Defaults to None.
    monitored_voltage_level_ids : Optional[list[str]], optional
        A list of IDs of voltage levels to be monitored during the analysis. If None, all voltage levels will be monitored.
        Defaults to None.
    monitored_branch_ids : Optional[list[str]], optional
        A list of IDs of branches to be monitored during the analysis. If None, all branches will be monitored.
        Defaults to None.
    run_ac : bool, optional
        If True, the analysis will be run using AC load flow. If False, it will be run using DC load flow.
        Defaults to True.
    loadflow_parameter : Optional[LoadFlowParameters], optional
        The load flow parameters to use for the analysis. If None, default parameters will be used.
        Defaults to None.
    """
    if loadflow_parameter is None:
        loadflow_parameter = get_powsybl_loadflow_parameter("real")

    sa_param = SecurityParameters(
        load_flow_parameters=loadflow_parameter,
        provider_parameters={"threadCount": "20", "contingencyPropagation": "false"},
    )

    security_analysis = pypowsybl.security.create_analysis()
    if outage_grid_ids is None:
        outage_grid_ids = list(net.get_branches(attributes=[]).index)
    if monitored_voltage_level_ids is None:
        monitored_voltage_level_ids = list(net.get_voltage_levels(attributes=[]).index)
    if monitored_branch_ids is None:
        monitored_branch_ids = list(net.get_branches(attributes=[]).index)

    security_analysis.add_single_element_contingencies(outage_grid_ids)

    security_analysis.add_monitored_elements(voltage_level_ids=monitored_voltage_level_ids, branch_ids=monitored_branch_ids)

    if run_ac:
        results = security_analysis.run_ac(net, parameters=sa_param)
    else:
        results = security_analysis.run_dc(net, parameters=sa_param)

    return results


def get_bus_branch_ids_for_n1_results(net: Network, security_analysis_result: SecurityAnalysisResult) -> pd.DataFrame:
    """Get the bus_branch IDs for the N-1 results.

    The open loadflow results returns a mixture of bus ids. We want the bus_id refering to the Bus-Branch model.

    Parameters
    ----------
    net : Network
        The powsybl network to analyze.
    security_analysis_result : SecurityAnalysisResult
        The results of the security analysis.

    Returns
    -------
    pd.DataFrame
        A DataFrame containing the bus IDs for the bus-branch model.
        security_analysis_result.bus_results now contains the "bus_id_bus_branch" column.
    """
    vl = net.get_voltage_levels(attributes=["nominal_v"])
    sa_bus_results = security_analysis_result.bus_results.reset_index()
    sa_bus_results = sa_bus_results.merge(vl, left_on="voltage_level_id", right_index=True, how="left")
    sa_bus_results["v_mag_pu"] = sa_bus_results["v_mag"] / sa_bus_results["nominal_v"]
    sa_bus_results["v_angle_rad"] = sa_bus_results["v_angle"] * np.pi / 180.0

    buses = net.get_bus_breaker_view_buses(attributes=["bus_id"])
    sa_bus_results = sa_bus_results.merge(
        buses, left_on="bus_id", right_index=True, suffixes=("_bus_breaker_view", ""), how="left"
    )
    sa_bus_results.sort_values(by=["bus_id"], inplace=True)
    # drop duplicates that can appear due to bus breaker view
    # drop duplictated bus_ids per unique contingency_id
    duplicates = sa_bus_results.duplicated(subset=["contingency_id", "bus_id"], keep="first")
    sa_bus_results = sa_bus_results[~duplicates]
    sa_bus_results = sa_bus_results.set_index("contingency_id")

    return sa_bus_results


def _load_test_grid(
    get_net: callable,
    use_reactive_limits: bool = False,
    set_limited_generators_to_not_voltage_regulator: bool = False,
) -> tuple[Network, NetworkInformation, JacobianInterface]:
    """Load a test powsybl grid and prepare the network data and Jacobian."""
    net = get_net()  # type: pypowsybl.network.Network
    try:
        select_a_generator_as_slack_and_run_loadflow(net)
    except Exception as e:
        pytest.skip(f"Slack selection failed: {e}")
    pypowsybl.network.replace_3_windings_transformers_with_3_2_windings_transformers(net)

    net.per_unit = True
    loadflow_parameter = get_powsybl_loadflow_parameter("hotstart_test")
    loadflow_parameter.provider_parameters["newtonRaphsonConvEpsPerEq"] = "1e-12"
    loadflow_parameter.use_reactive_limits = use_reactive_limits
    loadflow_res_n0 = pypowsybl.loadflow.run_ac(net, parameters=loadflow_parameter)[0]
    if loadflow_res_n0.status != pypowsybl._pypowsybl.LoadFlowComponentStatus.CONVERGED:
        raise ValueError(
            f"Load flow did not converge. Status: {loadflow_res_n0.status}, "
            f"Status text: {loadflow_res_n0.status_text}, "
            f"Reference bus ID: {loadflow_res_n0.reference_bus_id}"
        )

    # fix the voltage regulator to False for generators that are at their reactive limits
    # ensures same behavior between pypowsybl load flow and our solver regarding reactive limits
    if set_limited_generators_to_not_voltage_regulator and use_reactive_limits:
        g = net.get_generators(attributes=["max_q_at_p", "min_q_at_p", "q", "voltage_regulator_on"])
        threshold = 1e-9
        powsybl_g_switch = g[(g["q"] > -g["min_q_at_p"] - threshold) | (g["q"] < -g["max_q_at_p"] + threshold)]
        powsybl_g_switch = powsybl_g_switch[["voltage_regulator_on", "q"]]
        powsybl_g_switch.rename(columns={"q": "target_q"}, inplace=True)
        powsybl_g_switch.loc[:, "voltage_regulator_on"] = False
        powsybl_g_switch.loc[:, "target_q"] = -powsybl_g_switch.loc[:, "target_q"]
        net.update_generators(powsybl_g_switch)
        loadflow_res_n0 = pypowsybl.loadflow.run_ac(net, parameters=loadflow_parameter)[0]
        if loadflow_res_n0.status != pypowsybl._pypowsybl.LoadFlowComponentStatus.CONVERGED:
            raise ValueError(
                f"Load flow did not converge. Status: {loadflow_res_n0.status}, "
                f"Status text: {loadflow_res_n0.status_text}, "
                f"Reference bus ID: {loadflow_res_n0.reference_bus_id}"
            )

    network_info = create_network_data_pypowsybl(net)
    jacobian_data = get_jacobian_data_from_network_data(
        network_info.dynamic_network_data,
    )

    return net, network_info, jacobian_data
